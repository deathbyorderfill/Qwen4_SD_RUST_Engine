// ferrite-qwen4: tensor-core multi-row GEMMs (bf16 FMT=0, NVFP4 FMT=1, MXFP8 FMT=3)
// and grouped NVFP4/BF16 routed experts for Qwen4-35B-A3B (D=2048, SD=8192, HC_R=256, NE=256, TOPK=8, I=512).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>
#include "pdl.h"
typedef __nv_bfloat16 bf16;

#define Q4_D 2048
#define Q4_SD 8192
#define Q4_HCR 256
#define Q4_NE 256
#define Q4_TOPK 8
#define Q4_NSLOTS 9
#define Q4_MOE_I 512
#define Q4_GU_TOT 8192
#define Q4_ACT_TOT 4096

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldw16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// opt-dec FERRITE_PF (host sets g_pf once; default 0 = off): before PDL_WAIT, a dependent-launched GEMV issues L2 bulk prefetches
// for the rest of its CTA's weight slab, so the DRAM streams it while the predecessor chain (latency-bound kernels) still runs.
// Prefetch has no effect on results. bit 1: coal dense/multi (mix_out, hcr_down, shared down, head).
__device__ int g_pf = 0;
// opt-dec2 FERRITE_SFF_TRACE (measurement only): per-launch per-CTA globaltimer stamps of the fused expert kernel
__device__ unsigned long long* g_sfftr = nullptr;
__device__ int g_sfftr_n = 0;
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void sfftr(int k) { if (g_sfftr) { const int n = *(volatile int*)&g_sfftr_n; if (n < 64) g_sfftr[((size_t)n * 64 + blockIdx.x) * 8 + k] = gtime(); } }
__device__ __forceinline__ void pf_l2(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pf_l2_line(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
__device__ __forceinline__ uint2 ldw8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t lds4(const void* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t lds2(const void* p) { unsigned short r; asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t lds1(const void* p) { unsigned short r; asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(r) : "l"(p)); return r; }
__device__ __forceinline__ float e4m3v(uint32_t b) { __nv_fp8_e4m3 v; v.__x = (__nv_fp8_storage_t)(b & 0xff); return float(v); }
__device__ __forceinline__ uint32_t bf2(float s) { __nv_bfloat162 h = __floats2bfloat162_rn(s, s); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t e2m1bf(uint32_t q) {
    const uint32_t m = q & 7u;
    const uint32_t mag = m < 2u ? (m ? 0x3F00u : 0u) : ((((m >> 1) + 126u) << 7) | ((m & 1u) << 6));
    return mag | ((q & 8u) << 12);
}
__device__ __forceinline__ uint32_t e4m3x2bf(uint32_t c, float sc) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)c, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    __nv_bfloat162 r = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t fp4x2(uint32_t c) { return e2m1bf(c & 15u) | (e2m1bf((c >> 4) & 15u) << 16); }
// Positive FP8 E4M3 byte (0..126) -> BF16 bits: normal (b>=8) is 1 shift + 1 add!
__device__ __forceinline__ uint32_t e4m3_pos_bf(uint32_t b) {
    if (b >= 8u) return (b << 4) + 0x3C00u;
    if (b == 0u) return 0u;
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(float(b) * (1.0f / 512.0f)));
}
// Native NVFP2-Dual-G8 pre-scaled decode: 2 codes (4 bits) -> bf16x2 using pre-scaled {lo, hi} + sign bit (zero hmul2u!)
__device__ __forceinline__ uint32_t dual2x2_ps(uint32_t c, uint32_t lo, uint32_t hi) {
    uint32_t v0 = ((c & 1u) ? hi : lo) | ((c & 2u) << 14);
    uint32_t v1 = ((c & 4u) ? hi : lo) | ((c & 8u) << 12);
    return v0 | (v1 << 16);
}

// FMT 0 bf16 [N][K]; FMT 1 NVFP4 codes [N][K/2] + scales [N][K/16];
// FMT 2 NVFP2-Dual-G8 codes [N][K/4] + dual-cb e4m3 scales [N][K/8]; FMT 3 MXFP8 codes [N][K] + e8m0 scales [N][K/32].
template <int FMT, int R>
struct WRaw {
    static constexpr int NW = FMT == 0 ? R / 2 : (FMT == 1 ? R / 8 : (FMT == 2 ? R / 16 : R / 4));
    uint32_t ca[NW], cb[NW], sa, sb;
    __device__ __forceinline__ void load_sm(const uint8_t* Wsm, const uint8_t* Ssm, int wrb, int srb, int rA, int rB, int t) {
        if (FMT == 0) {
            const uint8_t* wa = Wsm + rA * wrb + 16 * t; const uint8_t* wb = Wsm + rB * wrb + 16 * t;
#pragma unroll
            for (int i = 0; i < R / 8; i++) {
                const uint4 x = *reinterpret_cast<const uint4*>(wa + 64 * i), y = *reinterpret_cast<const uint4*>(wb + 64 * i);
                ca[4 * i] = x.x; ca[4 * i + 1] = x.y; ca[4 * i + 2] = x.z; ca[4 * i + 3] = x.w;
                cb[4 * i] = y.x; cb[4 * i + 1] = y.y; cb[4 * i + 2] = y.z; cb[4 * i + 3] = y.w;
            }
            sa = sb = 0;
        } else if (FMT == 3) {
            const uint8_t* pa = Wsm + rA * wrb + 16 * t; const uint8_t* pb = Wsm + rB * wrb + 16 * t;
            sa = sb = 0;
#pragma unroll
            for (int i = 0; i < R / 16; i++) {
                const uint4 x = *reinterpret_cast<const uint4*>(pa + 64 * i), y = *reinterpret_cast<const uint4*>(pb + 64 * i);
                ca[4 * i] = x.x; ca[4 * i + 1] = x.y; ca[4 * i + 2] = x.z; ca[4 * i + 3] = x.w;
                cb[4 * i] = y.x; cb[4 * i + 1] = y.y; cb[4 * i + 2] = y.z; cb[4 * i + 3] = y.w;
                const int grp = (16 * t + 64 * i) >> 5;
                sa |= (uint32_t)Ssm[rA * srb + grp] << (8 * i);
                sb |= (uint32_t)Ssm[rB * srb + grp] << (8 * i);
            }
        } else if (FMT == 2) {
            const uint8_t* pa = Wsm + rA * wrb + ((t * R) >> 2); const uint8_t* pb = Wsm + rB * wrb + ((t * R) >> 2);
            if (NW == 2) { const uint2 x = *reinterpret_cast<const uint2*>(pa), y = *reinterpret_cast<const uint2*>(pb); ca[0] = x.x; ca[1] = x.y; cb[0] = y.x; cb[1] = y.y; }
            else { ca[0] = *reinterpret_cast<const uint32_t*>(pa); cb[0] = *reinterpret_cast<const uint32_t*>(pb); }
            constexpr int NS = R / 8;
            const uint8_t* s_a = Ssm + rA * srb + ((t * R) >> 3); const uint8_t* s_b = Ssm + rB * srb + ((t * R) >> 3);
            if (NS == 4) { sa = *reinterpret_cast<const uint32_t*>(s_a); sb = *reinterpret_cast<const uint32_t*>(s_b); }
            else { sa = *reinterpret_cast<const unsigned short*>(s_a); sb = *reinterpret_cast<const unsigned short*>(s_b); }
        } else {
            const uint8_t* pa = Wsm + rA * wrb + ((t * R) >> 1); const uint8_t* pb = Wsm + rB * wrb + ((t * R) >> 1);
            if (NW == 4) { const uint4 x = *reinterpret_cast<const uint4*>(pa), y = *reinterpret_cast<const uint4*>(pb); ca[0] = x.x; ca[1] = x.y; ca[2] = x.z; ca[3] = x.w; cb[0] = y.x; cb[1] = y.y; cb[2] = y.z; cb[3] = y.w; }
            else { const uint2 x = *reinterpret_cast<const uint2*>(pa), y = *reinterpret_cast<const uint2*>(pb); ca[0] = x.x; ca[1] = x.y; cb[0] = y.x; cb[1] = y.y; }
            constexpr int NS = R / 16;
            const uint8_t* s_a = Ssm + rA * srb + ((t * R) >> 4); const uint8_t* s_b = Ssm + rB * srb + ((t * R) >> 4);
            if (NS == 4) { sa = *reinterpret_cast<const uint32_t*>(s_a); sb = *reinterpret_cast<const uint32_t*>(s_b); }
            else if (NS == 2) { sa = *reinterpret_cast<const unsigned short*>(s_a); sb = *reinterpret_cast<const unsigned short*>(s_b); }
            else { sa = *s_a; sb = *s_b; }
        }
    }
    __device__ __forceinline__ void load(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int K, int rA, int rB, int kb, int t) {
        const int k = kb + t * R;
        if (FMT == 0) {
            const bf16* wa = reinterpret_cast<const bf16*>(W) + (size_t)rA * K + kb + 8 * t;
            const bf16* wb = reinterpret_cast<const bf16*>(W) + (size_t)rB * K + kb + 8 * t;
#pragma unroll
            for (int i = 0; i < R / 8; i++) {
                uint4 x = ldw16(wa + 32 * i), y = ldw16(wb + 32 * i);
                ca[4 * i] = x.x; ca[4 * i + 1] = x.y; ca[4 * i + 2] = x.z; ca[4 * i + 3] = x.w;
                cb[4 * i] = y.x; cb[4 * i + 1] = y.y; cb[4 * i + 2] = y.z; cb[4 * i + 3] = y.w;
            }
            sa = sb = 0;
        } else if (FMT == 3) {
            const uint8_t* pa = W + (size_t)rA * K + kb + 16 * t;
            const uint8_t* pb = W + (size_t)rB * K + kb + 16 * t;
            sa = sb = 0;
#pragma unroll
            for (int i = 0; i < R / 16; i++) {
                uint4 x = ldw16(pa + 64 * i), y = ldw16(pb + 64 * i);
                ca[4 * i] = x.x; ca[4 * i + 1] = x.y; ca[4 * i + 2] = x.z; ca[4 * i + 3] = x.w;
                cb[4 * i] = y.x; cb[4 * i + 1] = y.y; cb[4 * i + 2] = y.z; cb[4 * i + 3] = y.w;
                const int grp = (kb + 16 * t + 64 * i) >> 5;
                sa |= lds1(Ws + (size_t)rA * (K >> 5) + grp) << (8 * i);
                sb |= lds1(Ws + (size_t)rB * (K >> 5) + grp) << (8 * i);
            }
        } else if (FMT == 2) {
            const uint8_t* pa = W + (size_t)rA * (K >> 2) + (k >> 2);
            const uint8_t* pb = W + (size_t)rB * (K >> 2) + (k >> 2);
            if (NW == 2) { uint2 x = ldw8(pa), y = ldw8(pb); ca[0] = x.x; ca[1] = x.y; cb[0] = y.x; cb[1] = y.y; }
            else { ca[0] = lds4(pa); cb[0] = lds4(pb); }
            const uint8_t* s_a = Ws + (size_t)rA * (K >> 3) + (k >> 3);
            const uint8_t* s_b = Ws + (size_t)rB * (K >> 3) + (k >> 3);
            constexpr int NS = R / 8;
            if (NS == 4) { sa = lds4(s_a); sb = lds4(s_b); } else { sa = lds2(s_a); sb = lds2(s_b); }
        } else {
            const uint8_t* pa = W + (size_t)rA * (K >> 1) + (k >> 1);
            const uint8_t* pb = W + (size_t)rB * (K >> 1) + (k >> 1);
            if (NW == 4) { uint4 x = ldw16(pa), y = ldw16(pb); ca[0] = x.x; ca[1] = x.y; ca[2] = x.z; ca[3] = x.w; cb[0] = y.x; cb[1] = y.y; cb[2] = y.z; cb[3] = y.w; }
            else { uint2 x = ldw8(pa), y = ldw8(pb); ca[0] = x.x; ca[1] = x.y; cb[0] = y.x; cb[1] = y.y; }
            const uint8_t* s_a = Ws + (size_t)rA * (K >> 4) + (k >> 4);
            const uint8_t* s_b = Ws + (size_t)rB * (K >> 4) + (k >> 4);
            constexpr int NS = R / 16;
            if (NS == 4) { sa = lds4(s_a); sb = lds4(s_b); } else if (NS == 2) { sa = lds2(s_a); sb = lds2(s_b); } else { sa = lds1(s_a); sb = lds1(s_b); }
        }
    }
};

template <int FMT, int R>
struct WFrag {
    uint32_t a[R / 4][4];
    __device__ __forceinline__ void decode(const WRaw<FMT, R>& w) {
        if (FMT == 0) {
#pragma unroll
            for (int s = 0; s < R / 4; s++) { a[s][0] = w.ca[2 * s]; a[s][1] = w.cb[2 * s]; a[s][2] = w.ca[2 * s + 1]; a[s][3] = w.cb[2 * s + 1]; }
        } else if (FMT == 3) {
#pragma unroll
            for (int s = 0; s < R / 4; s++) {
                const int i = s / 4;
                const float sA = __uint_as_float(((w.sa >> (8 * i)) & 0xffu) << 23), sB = __uint_as_float(((w.sb >> (8 * i)) & 0xffu) << 23);
                a[s][0] = e4m3x2bf(w.ca[s] & 0xffffu, sA);   a[s][1] = e4m3x2bf(w.cb[s] & 0xffffu, sB);
                a[s][2] = e4m3x2bf(w.ca[s] >> 16, sA);       a[s][3] = e4m3x2bf(w.cb[s] >> 16, sB);
            }
        } else if (FMT == 2) {
            // Bit-exact integer E4M3->BF16 + lo = s - 0x80 + 1 packed hmul2u for {hiA, hiB} per group of 8!
#pragma unroll
            for (int grp = 0; grp < R / 8; grp++) {
                const uint32_t sba = (w.sa >> (8 * grp)) & 0xffu, sbb = (w.sb >> (8 * grp)) & 0xffu;
                const uint32_t sA = e4m3_pos_bf(sba & 0x7fu), sB = e4m3_pos_bf(sbb & 0x7fu);
                const uint32_t loA = sA ? (sA - 0x0080u) : 0u, loB = sB ? (sB - 0x0080u) : 0u;
                const uint32_t hiM = ((sba & 0x80u) ? 0x4020u : 0x3FC0u) | (((sbb & 0x80u) ? 0x4020u : 0x3FC0u) << 16);
                const uint32_t hiAB = hmul2u(sA | (sB << 16), hiM);
                const uint32_t hiA = hiAB & 0xffffu, hiB = hiAB >> 16;
                const uint32_t wca = w.ca[grp >> 1] >> (16 * (grp & 1)), wcb = w.cb[grp >> 1] >> (16 * (grp & 1));
                const int s0 = 2 * grp, s1 = s0 + 1;
                a[s0][0] = dual2x2_ps(wca, loA, hiA);       a[s0][1] = dual2x2_ps(wcb, loB, hiB);
                a[s0][2] = dual2x2_ps(wca >> 4, loA, hiA);  a[s0][3] = dual2x2_ps(wcb >> 4, loB, hiB);
                a[s1][0] = dual2x2_ps(wca >> 8, loA, hiA);  a[s1][1] = dual2x2_ps(wcb >> 8, loB, hiB);
                a[s1][2] = dual2x2_ps(wca >> 12, loA, hiA); a[s1][3] = dual2x2_ps(wcb >> 12, loB, hiB);
            }
        } else {
#pragma unroll
            for (int s = 0; s < R / 4; s++) {
                const int grp = s / 4;
                const uint32_t sA = bf2(e4m3v(w.sa >> (8 * grp))), sB = bf2(e4m3v(w.sb >> (8 * grp)));
                const uint32_t wa = w.ca[s / 2] >> (16 * (s & 1)), wb = w.cb[s / 2] >> (16 * (s & 1));
                a[s][0] = hmul2u(fp4x2(wa), sA);        a[s][1] = hmul2u(fp4x2(wb), sB);
                a[s][2] = hmul2u(fp4x2(wa >> 8), sA);   a[s][3] = hmul2u(fp4x2(wb >> 8), sB);
            }
        }
    }
};

template <int FMT, int R, int CT, int WT>
__device__ __forceinline__ void warp_tiles(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K, int n0, int k0, int k1,
                                           const bf16* const* xc, float (*acc)[CT][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int rA[WT], rB[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) {
        rA[w] = min(n0 + 16 * w + g, N - 1); rB[w] = min(n0 + 16 * w + g + 8, N - 1);
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[w][c][0] = acc[w][c][1] = acc[w][c][2] = acc[w][c][3] = 0.f; }
    }
    WRaw<FMT, R> cur[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) cur[w].load(W, Ws, K, rA[w], rB[w], k0, t);
    PDL_WAIT;
#pragma unroll 1
    for (int kb = k0; kb < k1; kb += 4 * R) {
        const int k = kb + t * R;
        WRaw<FMT, R> nxt[WT];
        if (kb + 4 * R < k1) {
#pragma unroll
            for (int w = 0; w < WT; w++) nxt[w].load(W, Ws, K, rA[w], rB[w], kb + 4 * R, t);
#pragma unroll
            for (int c = 0; c < CT; c++) if (xc[c]) asm volatile("prefetch.global.L1 [%0];" :: "l"(xc[c] + (FMT == 0 ? kb + 8 * t : (FMT == 3 ? kb + 16 * t : k)) + 4 * R));
        }
#pragma unroll
        for (int w = 0; w < WT; w++) {
            WFrag<FMT, R> wf;
            wf.decode(cur[w]);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                uint32_t xb[R / 2];
                if (xc[c]) {
                    const bf16* xq = FMT == 0 ? xc[c] + kb + 8 * t : (FMT == 3 ? xc[c] + kb + 16 * t : xc[c] + k);
#pragma unroll
                    for (int i = 0; i < R / 8; i++) {
                        const bf16* pp = xq + (FMT == 0 ? 32 * i : (FMT == 3 ? 64 * (i / 2) + 8 * (i % 2) : 8 * i));
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "l"(pp));
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < R / 2; i++) xb[i] = 0u;
                }
#pragma unroll
                for (int s = 0; s < R / 4; s++) mma16816(acc[w][c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
            }
        }
#pragma unroll
        for (int w = 0; w < WT; w++) cur[w] = nxt[w];
    }
}
template <int FMT, int R, int CT>
__device__ __forceinline__ void warp_tile(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K, int n0, int k0, int k1,
                                          const bf16* const* xc, float (*acc)[4]) {
    warp_tiles<FMT, R, CT, 1>(W, Ws, N, K, n0, k0, k1, xc, reinterpret_cast<float (*)[CT][4]>(acc));
}

template <int FMT, int R, int CT>
__device__ __forceinline__ void tc_dense_blk(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2, const bf16* __restrict__ X, int ldx,
                                             float* __restrict__ Y, int ldy, int N, int K, int M, int bx, int by, int z, int ks) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (bx * 4 + warp) * 16;
    if (n0 >= N) return;
    const int m0 = by * 8 * CT;
    const int kc = K / ks, k0 = z * kc;
    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { const int m = m0 + c * 8 + g; xc[c] = m < M ? X + (size_t)m * ldx : nullptr; }
    float acc[CT][4];
    warp_tile<FMT, R, CT>(W, Ws, N, K, n0, k0, k0 + kc, xc, acc);
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}
template <int FMT, int R, int CT>
__device__ __forceinline__ void tc_dense_impl(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2, const bf16* __restrict__ X, int ldx,
                                              float* __restrict__ Y, int ldy, int N, int K, int M) {
    tc_dense_blk<FMT, R, CT>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z);
}
struct MultiMat { const uint8_t* w; const uint8_t* s; float* y; float ws2; int n, ldy, ks, b0, fmt; };
struct MultiArgs { MultiMat m[6]; int nmat, pad; };
template <int FMT, int R, int CT>
__device__ __forceinline__ void tc_multi_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 63) / 64;
    tc_dense_blk<FMT, R, CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
}
// Small-M fused HC up (rows permuted 4d+s) + sigmoid*normed + mean/4: grid (128, (M+8*CT-1)/(8*CT), 1) x 128
template <int FMT, int CT>
__device__ __forceinline__ void tc_upmix_small_impl(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X, int M,
                                                    const bf16* __restrict__ normed, bf16* __restrict__ mixed) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 4 + warp) * 16;
    const int m0 = blockIdx.y * 8 * CT;
    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { const int m = m0 + c * 8 + g; xc[c] = m < M ? X + (size_t)m * Q4_HCR : nullptr; }
    float acc[CT][4];
    warp_tile<FMT, 16, CT>(W, Ws, Q4_SD, Q4_HCR, n0, 0, Q4_HCR, xc, acc);
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                float term = 0.f;
                if (m < M) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d])));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                }
            }
        }
    }
}
#define TCUMS(F, CT) extern "C" __global__ void __launch_bounds__(128) tc_upmix_f##F##_c##CT(const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) { \
    PDL_LAUNCH; tc_upmix_small_impl<F, CT>(W, Ws, X, M, normed, mixed); }
TCUMS(0, 1) TCUMS(0, 2) TCUMS(0, 4) TCUMS(0, 8)
TCUMS(3, 1) TCUMS(3, 2) TCUMS(3, 4) TCUMS(3, 8)
#define TCMU(F, R, CT) extern "C" __global__ void __launch_bounds__(128) tc_multi_f##F##_r##R##_c##CT(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH;   \
        tc_multi_impl<F, R, CT>(a, X, ldx, K, M); }
#define TCMU_ALL(F, R) TCMU(F, R, 1) TCMU(F, R, 2) TCMU(F, R, 4) TCMU(F, R, 8)
TCMU_ALL(0, 16) TCMU_ALL(0, 32) TCMU_ALL(1, 16) TCMU_ALL(1, 32) TCMU_ALL(3, 16) TCMU_ALL(3, 32)
#define TCD(F, R, CT) extern "C" __global__ void __launch_bounds__(128) tc_dense_f##F##_r##R##_c##CT(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, \
        float* Y, int ldy, int N, int K, int M) { PDL_LAUNCH;   tc_dense_impl<F, R, CT>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M); }
#define TCD_ALL(F, R) TCD(F, R, 1) TCD(F, R, 2) TCD(F, R, 4) TCD(F, R, 8)
TCD_ALL(0, 16) TCD_ALL(0, 32) TCD_ALL(1, 16) TCD_ALL(1, 32) TCD_ALL(3, 16) TCD_ALL(3, 32)

// ---------------- Block-tiled & pipelined dense GEMMs ----------------
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void cp8(void* sdst, const void* gsrc) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp4(void* sdst, const void* gsrc) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }

template <int FMT, int R, int EPI = 0, int KSI = 0>
__device__ __forceinline__ void tc_tiled_blk(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2, const bf16* __restrict__ X, int ldx,
                                             float* __restrict__ Y, int ldy, int N, int K, int M, int bx, int by, int z, int ks,
                                             const bf16* __restrict__ normed = nullptr, bf16* __restrict__ mixed = nullptr) {
    constexpr int KI = 4 * R, XS = KI + 8, CT = 8;
    __shared__ __align__(16) bf16 xs[2][64 * XS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (bx * 8 + warp) * 16;
    const int m0 = by * 64;
    const int kc = K / ks;
    const int zb = KSI ? 0 : z, ze = KSI ? ks : z + 1;
    const int rA = min(n0 + g, N - 1), rB = min(n0 + g + 8, N - 1);
    float acc[CT][4], tot[CT][4];
    PDL_WAIT;
    for (int zz = zb; zz < ze; zz++) {
        const int k0 = zz * kc, k1 = k0 + kc;
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        WRaw<FMT, R> cur;
        cur.load(W, Ws, K, rA, rB, k0, t);
        auto stage = [&](int kb, int b) {
            constexpr int CH = KI / 8;
#pragma unroll
            for (int i = tid; i < 64 * CH; i += 256) {
                const int tok = i / CH, ch = i % CH, m = m0 + tok;
                cp16(&xs[b][tok * XS + ch * 8], X + (size_t)(m < M ? m : 0) * ldx + kb + ch * 8, m < M);
            }
            cp_commit();
        };
        stage(k0, 0);
        int buf = 0;
#pragma unroll 1
        for (int kb = k0; kb < k1; kb += KI) {
            WRaw<FMT, R> nxt;
            const bool more = kb + KI < k1;
            if (more) { stage(kb + KI, buf ^ 1); nxt.load(W, Ws, K, rA, rB, kb + KI, t); cp_wait<1>(); } else cp_wait<0>();
            __syncthreads();
            WFrag<FMT, R> wf;
            wf.decode(cur);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                uint32_t xb[R / 2];
                const bf16* xr = &xs[buf][(c * 8 + g) * XS];
#pragma unroll
                for (int i = 0; i < R / 8; i++) {
                    const int off = FMT == 0 ? 8 * t + 32 * i : (FMT == 3 ? 16 * t + 64 * (i / 2) + 8 * (i % 2) : t * R + 8 * i);
                    const uint32_t a = (uint32_t)__cvta_generic_to_shared(xr + off);
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "r"(a));
                }
#pragma unroll
                for (int s = 0; s < R / 4; s++) mma16816(acc[c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
            }
            __syncthreads();
            if (more) cur = nxt;
            buf ^= 1;
        }
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int q = 0; q < 4; q++) tot[c][q] = zz == zb ? acc[c][q] : tot[c][q] + acc[c][q];
    }
    if (KSI) ks = 1;
#pragma unroll
    for (int c = 0; c < CT; c++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[c][q] = tot[c][q];
    if (EPI == 1) {
        const int s_ = g & 3, q = g >> 2;
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int m = m0 + c * 8 + 2 * t + j;
                    float term = 0.f;
                    if (m < M && n0 < N) {
                        const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j] * ws2));
                        const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                        term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d])));
                    }
                    const int base = (lane & ~12);
                    const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                    const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                    if (s_ == 0 && m < M && n0 < N) {
                        float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                        mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                    }
                }
            }
        }
        return;
    }
    if (n0 >= N) return;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}

template <int FMT, int R> struct PtGeo {
    static constexpr int KI = 4 * R, XS = KI + 8;
    static constexpr int WRB = FMT == 0 ? 2 * KI : (FMT == 1 ? KI / 2 : KI);
    static constexpr int SRB = FMT == 1 ? KI / 16 : (FMT == 3 ? KI / 32 : 0);
    static constexpr int WB = 128 * WRB, SB = 128 * SRB, XB = 64 * XS * 2, STB = WB + SB + XB;
};
template <int FMT, int R, int KSI, int S>
__device__ __forceinline__ void tc_ptiled_blk(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2, const bf16* __restrict__ X, int ldx,
                                              float* __restrict__ Y, int ldy, int N, int K, int M, int bx, int by, int z, int ks, uint8_t* sm) {
    using G = PtGeo<FMT, R>;
    constexpr int KI = G::KI, XS = G::XS, CT = 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (bx * 8 + warp) * 16, nb0 = bx * 128;
    const int m0 = by * 64;
    const int kc = K / ks;
    const int zb = KSI ? 0 : z, ze = KSI ? ks : z + 1;
    const int nit_z = kc / KI, nit = (ze - zb) * nit_z;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4], tot[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    PDL_WAIT;
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = (zb + it / nit_z) * kc + (it % nit_z) * KI;
        constexpr int CC = G::WRB / 16;
        for (int i = tid; i < 128 * CC; i += 256) {
            const int r = i / CC, ch = i % CC, gr = min(nb0 + r, N - 1);
            const uint8_t* src = FMT == 0 ? W + ((size_t)gr * K + kb) * 2 : (FMT == 1 ? W + (size_t)gr * (K / 2) + kb / 2 : W + (size_t)gr * K + kb);
            cp16(base + r * G::WRB + ch * 16, src + ch * 16, true);
        }
        if (FMT == 1 || FMT == 3) {
            constexpr int SRB = G::SRB > 0 ? G::SRB : 4;
            if (tid < 128) {
                const int gr = min(nb0 + tid, N - 1);
                const uint8_t* src = FMT == 1 ? Ws + (size_t)gr * (K / 16) + kb / 16 : Ws + (size_t)gr * (K / 32) + kb / 32;
                uint8_t* dst = base + G::WB + tid * SRB;
                if (SRB == 16) cp16(dst, src, true); else if (SRB == 8) cp8(dst, src); else if (SRB == 4) cp4(dst, src);
                else { for (int q = 0; q < SRB; q++) dst[q] = src[q]; }
            }
        }
        bf16* xs = reinterpret_cast<bf16*>(base + G::WB + G::SB);
        constexpr int CH = KI / 8;
        for (int i = tid; i < 64 * CH; i += 256) {
            const int tok = i / CH, ch = i % CH, m = m0 + tok;
            cp16(&xs[tok * XS + ch * 8], X + (size_t)(m < M ? m : 0) * ldx + kb + ch * 8, m < M);
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i, i); else cp_commit(); }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
        const uint8_t* base = sm + (it % S) * G::STB;
        WRaw<FMT, R> w;
        w.load_sm(base, base + G::WB, G::WRB, G::SRB, rA, rB, t);
        WFrag<FMT, R> wf;
        wf.decode(w);
        const bf16* xsb = reinterpret_cast<const bf16*>(base + G::WB + G::SB);
#pragma unroll
        for (int c = 0; c < CT; c++) {
            uint32_t xb[R / 2];
            const bf16* xr = &xsb[(c * 8 + g) * XS];
#pragma unroll
            for (int i = 0; i < R / 8; i++) {
                const int off = FMT == 0 ? 8 * t + 32 * i : (FMT == 3 ? 16 * t + 64 * (i / 2) + 8 * (i % 2) : t * R + 8 * i);
                const uint32_t a = (uint32_t)__cvta_generic_to_shared(xr + off);
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "r"(a));
            }
#pragma unroll
            for (int s = 0; s < R / 4; s++) mma16816(acc[c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
        }
        if ((it + 1) % nit_z == 0) {
            const bool first = it + 1 == nit_z;
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int q = 0; q < 4; q++) { tot[c][q] = first ? acc[c][q] : tot[c][q] + acc[c][q]; acc[c][q] = 0.f; }
        }
    }
    cp_wait<0>();
    if (KSI) ks = 1;
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    const float sc = (ks == 1) ? ws2 : 1.0f;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int ln = warp * 16 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lm = c * 8 + 2 * t + j;
                sY[lm * 128 + ln] = tot[c][2 * h + j] * sc;
            }
        }
    }
    __syncthreads();
    const bool y_bf = (ks == 1 && ldy < 0);
    const int ldy_eff = (ks == 1) ? (y_bf ? -ldy : ldy) : N;
    if (y_bf) {
        bf16* Ybf = reinterpret_cast<bf16*>(Y);
        if (nb0 + 128 <= N && ((ldy_eff & 3) == 0)) {
            for (int i = tid; i < 64 * 32; i += 256) {
                const int lm = i >> 5, c4 = i & 31, m = m0 + lm;
                if (m < M) {
                    const float4 fv = *reinterpret_cast<const float4*>(sY + lm * 128 + c4 * 4);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(Ybf + (size_t)m * ldy_eff + nb0 + c4 * 4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                }
            }
        } else {
            for (int i = tid; i < 64 * 128; i += 256) {
                const int lm = i >> 7, ln = i & 127, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Ybf[(size_t)m * ldy_eff + n] = __float2bfloat16_rn(sY[lm * 128 + ln]);
            }
        }
    } else {
        float* Yb = (ks == 1) ? Y : (Y + (size_t)z * M * N);
        if (nb0 + 128 <= N && ((ldy_eff & 3) == 0)) {
            for (int i = tid; i < 64 * 32; i += 256) {
                const int lm = i >> 5, c4 = i & 31, m = m0 + lm;
                if (m < M) *reinterpret_cast<float4*>(Yb + (size_t)m * ldy_eff + nb0 + c4 * 4) = *reinterpret_cast<const float4*>(sY + lm * 128 + c4 * 4);
            }
        } else {
            for (int i = tid; i < 64 * 128; i += 256) {
                const int lm = i >> 7, ln = i & 127, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Yb[(size_t)m * ldy_eff + n] = sY[lm * 128 + ln];
            }
        }
    }
}
// 2D L2 CTA swizzle: group GM=8 M-tiles across all N-tiles so both X (GM*64 rows) and W reuse L2 at large M (2048/4096).
__device__ __forceinline__ void swizzle_mn(int& mb, int& nb) {
    const int MB = gridDim.x, NB = gridDim.y;
    const int bid = (int)blockIdx.x + (int)blockIdx.y * MB;
    constexpr int GM = 8;
    const int stride = GM * NB;
    const int grp = bid / stride;
    const int first_m = grp * GM;
    const int gm = min(GM, MB - first_m);
    const int rem = bid - grp * stride;
    mb = first_m + rem % gm;
    nb = rem / gm;
}
template <int FMT, int R, int S>
__device__ __forceinline__ void tc_ptmulti_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M, uint8_t* sm) {
    int mb, ny; swizzle_mn(mb, ny);
    int i = 0;
    while (i + 1 < a.nmat && ny >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = ny - mm.b0, nb = (mm.n + 127) / 128;
    tc_ptiled_blk<FMT, R, 0, S>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, mb, local / nb, mm.ks, sm);
}
#define TCP(F, R, S) extern "C" __global__ void __launch_bounds__(256) tc_ptiled_f##F##_r##R##_s##S(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, \
        float* Y, int ldy, int N, int K, int M) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; int mb, nb; swizzle_mn(mb, nb); tc_ptiled_blk<F, R, 0, S>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, nb, mb, blockIdx.z, gridDim.z, ptsm); } \
    extern "C" __global__ void __launch_bounds__(256) tc_ptki_f##F##_r##R##_s##S(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, \
        float* Y, int ldy, int N, int K, int M, int ks) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; int mb, nb; swizzle_mn(mb, nb); tc_ptiled_blk<F, R, 1, S>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, nb, mb, 0, ks, ptsm); } \
    extern "C" __global__ void __launch_bounds__(256) tc_ptmulti_f##F##_r##R##_s##S(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; tc_ptmulti_impl<F, R, S>(a, X, ldx, K, M, ptsm); }
TCP(0, 16, 2) TCP(0, 16, 3) TCP(0, 32, 2) TCP(1, 16, 2) TCP(1, 16, 3) TCP(1, 32, 2) TCP(1, 32, 3) TCP(3, 16, 2) TCP(3, 16, 3) TCP(3, 32, 2) TCP(3, 32, 3)

template <int FMT, int R>
__device__ __forceinline__ void tc_tmulti_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 127) / 128;
    tc_tiled_blk<FMT, R>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
}
#define TCT(F, R) extern "C" __global__ void __launch_bounds__(256) tc_tiled_f##F##_r##R(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, \
        float* Y, int ldy, int N, int K, int M) { PDL_LAUNCH;  tc_tiled_blk<F, R>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z); } \
    extern "C" __global__ void __launch_bounds__(256) tc_tmulti_f##F##_r##R(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH;  tc_tmulti_impl<F, R>(a, X, ldx, K, M); }
TCT(0, 16) TCT(0, 32) TCT(1, 16) TCT(1, 32) TCT(3, 16) TCT(3, 32)
#define TCKI(F, R) extern "C" __global__ void __launch_bounds__(256) tc_tki_f##F##_r##R(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, \
        float* Y, int ldy, int N, int K, int M, int ks) { PDL_LAUNCH;  tc_tiled_blk<F, R, 0, 1>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, 0, ks); }
TCKI(0, 16) TCKI(0, 32) TCKI(1, 16) TCKI(1, 32) TCKI(3, 16) TCKI(3, 32)
extern "C" __global__ void __launch_bounds__(256) tc_upmix_f0_r16(const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) {
    PDL_LAUNCH;  tc_tiled_blk<0, 16, 1>(W, Ws, 1.0f, X, Q4_HCR, nullptr, 0, Q4_SD, Q4_HCR, M, blockIdx.x, blockIdx.y, 0, 1, normed, mixed); }
extern "C" __global__ void __launch_bounds__(256) tc_upmix_f3_r16(const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) {
    PDL_LAUNCH;  tc_tiled_blk<3, 16, 1>(W, Ws, 1.0f, X, Q4_HCR, nullptr, 0, Q4_SD, Q4_HCR, M, blockIdx.x, blockIdx.y, 0, 1, normed, mixed); }
// dst row n' = src row (n' % 4) * 2048 + n' / 4 (HC up rows: stream-major -> column-major). grid nrows x 64
extern "C" __global__ void permute_hc_rows(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int rowbytes) {
    const int np = blockIdx.x, n = (np & 3) * Q4_D + (np >> 2);
    for (int i = threadIdx.x; i < rowbytes; i += blockDim.x) dst[(size_t)np * rowbytes + i] = src[(size_t)n * rowbytes + i];
}

// ---------------- Grouped routed experts (256 experts, top-8, I=512, D=2048) ----------------
__device__ __forceinline__ void ysto(float* Y, size_t i, float v, int bfo) { if (bfo) reinterpret_cast<bf16*>(Y)[i] = __float2bfloat16_rn(v); else Y[i] = v; }
struct ExpPtr { const uint8_t *gc, *gs, *uc, *us, *dc, *ds; float wg, wu, wd, pad; };

__device__ int bscan256(int v, int* tot) {
    __shared__ int ws[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < 8 ? ws[lane] : 0;
        for (int o = 1; o < 8; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
        if (lane < 8) ws[lane] = s;
    }
    __syncthreads();
    const int ex = x - v + (w > 0 ? ws[w - 1] : 0);
    *tot = ws[7];
    __syncthreads();
    return ex;
}
// grid 1 x 256; smem npairs * 4
extern "C" __global__ void __launch_bounds__(256) moe_group(const int* __restrict__ ids, int npairs, int* __restrict__ ent, int* __restrict__ nexp, int* __restrict__ prs) { PDL_ENTRY 
    extern __shared__ int sid[];
    for (int i = threadIdx.x; i < npairs; i += 256) sid[i] = ids[i];
    __syncthreads();
    const int e = threadIdx.x;
    int cnt = 0;
    for (int p = 0; p < npairs; p++) cnt += sid[p] == e;
    int tot;
    const int start = bscan256(cnt, &tot);
    const int slot = bscan256(cnt > 0, &tot);
    if (cnt > 0) {
        ent[3 * slot] = e; ent[3 * slot + 1] = start; ent[3 * slot + 2] = cnt;
        int j = start;
        for (int p = 0; p < npairs; p++) if (sid[p] == e) prs[j++] = p;
    }
    if (e == 0) *nexp = tot;
}
extern "C" __global__ void __launch_bounds__(256) moe_group_c(const int* __restrict__ ids, int npairs, int chunk, int* __restrict__ ent, int* __restrict__ nexp, int* __restrict__ prs) { PDL_ENTRY
    extern __shared__ int sid[];
    for (int i = threadIdx.x; i < npairs; i += 256) sid[i] = ids[i];
    __syncthreads();
    const int e = threadIdx.x;
    int cnt = 0;
    for (int p = 0; p < npairs; p++) cnt += sid[p] == e;
    int tot;
    const int start = bscan256(cnt, &tot);
    const int nch = (cnt + chunk - 1) / chunk;
    const int slot = bscan256(nch, &tot);
    for (int c = 0; c < nch; c++) {
        ent[3 * (slot + c)] = e; ent[3 * (slot + c) + 1] = start + c * chunk; ent[3 * (slot + c) + 2] = min(chunk, cnt - c * chunk);
    }
    if (cnt > 0) { int j = start; for (int p = 0; p < npairs; p++) if (sid[p] == e) prs[j++] = p; }
    if (e == 0) *nexp = tot;
}
// grid 1 x 512; O(npairs / 512), no smem limit on npairs
extern "C" __global__ void __launch_bounds__(512) moe_group2(const int* __restrict__ ids, int npairs, int chunk, int* __restrict__ ent, int* __restrict__ nexp, int* __restrict__ prs) { PDL_ENTRY
    __shared__ int cnt[Q4_NE], cur[Q4_NE];
    const int tid = threadIdx.x;
    if (tid < Q4_NE) cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < npairs; p += 512) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    int c = 0, nch = 0;
    if (tid < Q4_NE) { c = cnt[tid]; nch = chunk > 0 ? (c + chunk - 1) / chunk : (c > 0); }
    __shared__ int ws[16], ws2[16];
    const int lane = tid & 31, w = tid >> 5;
    int x = c, y = nch;
    for (int o = 1; o < 32; o <<= 1) { int a = __shfl_up_sync(0xffffffffu, x, o), b = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) { x += a; y += b; } }
    if (lane == 31) { ws[w] = x; ws2[w] = y; }
    __syncthreads();
    if (w == 0) {
        int a = lane < 16 ? ws[lane] : 0, b = lane < 16 ? ws2[lane] : 0;
        for (int o = 1; o < 16; o <<= 1) { int a2 = __shfl_up_sync(0xffffffffu, a, o), b2 = __shfl_up_sync(0xffffffffu, b, o); if (lane >= o) { a += a2; b += b2; } }
        if (lane < 16) { ws[lane] = a; ws2[lane] = b; }
    }
    __syncthreads();
    const int start = x - c + (w > 0 ? ws[w - 1] : 0), slot = y - nch + (w > 0 ? ws2[w - 1] : 0);
    if (tid < Q4_NE) {
        cur[tid] = start;
        for (int q = 0; q < nch; q++) {
            ent[3 * (slot + q)] = tid; ent[3 * (slot + q) + 1] = start + (chunk > 0 ? q * chunk : 0);
            ent[3 * (slot + q) + 2] = chunk > 0 ? min(chunk, c - q * chunk) : c;
        }
        if (tid == Q4_NE - 1) *nexp = slot + nch;
    }
    __syncthreads();
    for (int p = tid; p < npairs; p += 512) { const int j = atomicAdd(&cur[ids[p]], 1); prs[j] = p; }
}

// Dedicated streaming R=64 (256 K-elems/iter) FP2D8 warp tile: full 64B ldw16 codes + full 32B ldw8 scales, zero WFrag reg bloat!
template <int CT, int WT>
__device__ __forceinline__ void warp_tiles_fp2d8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K, int n0, int k0, int k1,
                                                 const bf16* const* xc, float (*acc)[CT][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int rA[WT], rB[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) {
        rA[w] = min(n0 + 16 * w + g, N - 1); rB[w] = min(n0 + 16 * w + g + 8, N - 1);
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[w][c][0] = acc[w][c][1] = acc[w][c][2] = acc[w][c][3] = 0.f; }
    }
    struct Raw64 { uint4 ca, cb; uint2 sa, sb; };
    auto load64 = [&](Raw64& dst, int r0, int r1, int kb) {
        const int k = kb + t * 64;
        dst.ca = ldw16(W + (size_t)r0 * (K >> 2) + (k >> 2));
        dst.cb = ldw16(W + (size_t)r1 * (K >> 2) + (k >> 2));
        dst.sa = ldw8(Ws + (size_t)r0 * (K >> 3) + (k >> 3));
        dst.sb = ldw8(Ws + (size_t)r1 * (K >> 3) + (k >> 3));
    };
    Raw64 cur[WT];
#pragma unroll
    for (int w = 0; w < WT; w++) load64(cur[w], rA[w], rB[w], k0);
    PDL_WAIT;
#pragma unroll 1
    for (int kb = k0; kb < k1; kb += 256) {
        const int k = kb + t * 64;
        Raw64 nxt[WT];
        if (kb + 256 < k1) {
#pragma unroll
            for (int w = 0; w < WT; w++) load64(nxt[w], rA[w], rB[w], kb + 256);
#pragma unroll
            for (int c = 0; c < CT; c++) if (xc[c]) asm volatile("prefetch.global.L1 [%0];" :: "l"(xc[c] + k + 256));
        }
#pragma unroll
        for (int w = 0; w < WT; w++) {
            const uint32_t ca_a[4] = {cur[w].ca.x, cur[w].ca.y, cur[w].ca.z, cur[w].ca.w};
            const uint32_t cb_a[4] = {cur[w].cb.x, cur[w].cb.y, cur[w].cb.z, cur[w].cb.w};
            const uint32_t sa_a[2] = {cur[w].sa.x, cur[w].sa.y};
            const uint32_t sb_a[2] = {cur[w].sb.x, cur[w].sb.y};
#pragma unroll
            for (int grp = 0; grp < 8; grp++) {
                const uint32_t sba = (sa_a[grp >> 2] >> (8 * (grp & 3))) & 0xffu;
                const uint32_t sbb = (sb_a[grp >> 2] >> (8 * (grp & 3))) & 0xffu;
                const uint32_t sA = e4m3_pos_bf(sba & 0x7fu), sB = e4m3_pos_bf(sbb & 0x7fu);
                const uint32_t loA = sA ? (sA - 0x0080u) : 0u, loB = sB ? (sB - 0x0080u) : 0u;
                const uint32_t hiM = ((sba & 0x80u) ? 0x4020u : 0x3FC0u) | (((sbb & 0x80u) ? 0x4020u : 0x3FC0u) << 16);
                const uint32_t hiAB = hmul2u(sA | (sB << 16), hiM);
                const uint32_t hiA = hiAB & 0xffffu, hiB = hiAB >> 16;
                const uint32_t wca = ca_a[grp >> 1] >> (16 * (grp & 1));
                const uint32_t wcb = cb_a[grp >> 1] >> (16 * (grp & 1));
                const uint32_t a00 = dual2x2_ps(wca, loA, hiA),      a01 = dual2x2_ps(wcb, loB, hiB);
                const uint32_t a02 = dual2x2_ps(wca >> 4, loA, hiA), a03 = dual2x2_ps(wcb >> 4, loB, hiB);
                const uint32_t a10 = dual2x2_ps(wca >> 8, loA, hiA), a11 = dual2x2_ps(wcb >> 8, loB, hiB);
                const uint32_t a12 = dual2x2_ps(wca >> 12, loA, hiA),a13 = dual2x2_ps(wcb >> 12, loB, hiB);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                    uint4 xb = make_uint4(0u, 0u, 0u, 0u);
                    if (xc[c]) {
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(xc[c] + k + 8 * grp));
                    }
                    mma16816(acc[w][c], a00, a01, a02, a03, xb.x, xb.y);
                    mma16816(acc[w][c], a10, a11, a12, a13, xb.z, xb.w);
                }
            }
        }
#pragma unroll
        for (int w = 0; w < WT; w++) cur[w] = nxt[w];
    }
}

// GU = 1: gate+up as N = 1024 (rows < 512 gate, >= 512 up), K = 2048.
// GU = 0: down as N = 2048, K = 512.
template <int FMT, int GU, int R, int CT, int WT>
__device__ __forceinline__ void tc_moe_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                            const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    constexpr int K = GU ? Q4_D : Q4_MOE_I;
    const int n0 = (blockIdx.x * 4 + warp) * 16 * WT;
    const ExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (n0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int nl = GU ? (n0 % Q4_MOE_I) : n0;
    for (int c0 = 0; c0 < cnt; c0 += 8 * CT) {
        const bf16* xc[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) {
            const int j = c0 + c * 8 + g;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; xc[c] = GU ? X + (size_t)row * Q4_D : X + (size_t)row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else xc[c] = nullptr;
        }
        float acc[WT][CT][4];
        if (FMT == 2) warp_tiles_fp2d8<CT, WT>(W, Ws, GU ? Q4_MOE_I : Q4_D, K, nl, 0, K, xc, acc);
        else warp_tiles<FMT, R, CT, WT>(W, Ws, GU ? Q4_MOE_I : Q4_D, K, nl, 0, K, xc, acc);
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
#pragma unroll
                    for (int w = 0; w < WT; w++) { ysto(Y, yb + 16 * w + g, acc[w][c][j2] * ws2, bfo); ysto(Y, yb + 16 * w + g + 8, acc[w][c][2 + j2] * ws2, bfo); }
                }
            }
        }
    }
}
#define TCM4(GU, CT, WT) extern "C" __global__ void __launch_bounds__(128) tc_moe4_g##GU##_c##CT##_w##WT(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, \
        const bf16* X, float* Y, int bfo) { PDL_ENTRY  tc_moe_impl<1, GU, 32, CT, WT>(ep, ent, nexp, prs, X, Y, bfo); }
TCM4(1, 1, 1) TCM4(1, 2, 1) TCM4(1, 4, 1) TCM4(1, 1, 2) TCM4(1, 2, 2) TCM4(1, 4, 2)
TCM4(0, 1, 1) TCM4(0, 2, 1) TCM4(0, 4, 1) TCM4(0, 1, 2) TCM4(0, 2, 2) TCM4(0, 4, 2)
#define TCM2(GU, CT, WT) extern "C" __global__ void __launch_bounds__(128) tc_moe2_g##GU##_c##CT##_w##WT(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, \
        const bf16* X, float* Y, int bfo) { PDL_ENTRY  tc_moe_impl<2, GU, 32, CT, WT>(ep, ent, nexp, prs, X, Y, bfo); }
TCM2(1, 1, 1) TCM2(1, 2, 1) TCM2(1, 4, 1) TCM2(1, 1, 2) TCM2(1, 2, 2) TCM2(1, 4, 2)
TCM2(0, 1, 1) TCM2(0, 2, 1) TCM2(0, 4, 1) TCM2(0, 1, 2) TCM2(0, 2, 2) TCM2(0, 4, 2)
#define TCM0(GU, CT) extern "C" __global__ void __launch_bounds__(128) tc_moe0_g##GU##_c##CT(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, \
        const bf16* X, float* Y, int bfo) { PDL_ENTRY  tc_moe_impl<0, GU, 32, CT, 1>(ep, ent, nexp, prs, X, Y, bfo); }
TCM0(1, 1) TCM0(1, 2) TCM0(1, 4) TCM0(0, 1) TCM0(0, 2) TCM0(0, 4)

// Block-tiled NVFP4 MoE (double-buffered cp.async activations + register-prefetched weights): grid (N/128, entries) x 256
template <int GU, int R>
__device__ __forceinline__ void tc_tmoe4_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                              const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 4 * R, XS = KI + 8, CT = 4, TOK = 32;
    constexpr int K = GU ? Q4_D : Q4_MOE_I;
    __shared__ __align__(16) bf16 xs[2][TOK * XS];
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int n0 = (blockIdx.x * 8 + warp) * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (n0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int nl = GU ? (n0 % Q4_MOE_I) : n0;
    const int NR = GU ? Q4_MOE_I : Q4_D;
    const int rA = min(nl + g, NR - 1), rB = min(nl + g + 8, NR - 1);
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; srow[tid] = GU ? row * Q4_D : row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else srow[tid] = -1;
        }
        __syncthreads();
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        WRaw<1, R> cur;
        cur.load(W, Ws, K, rA, rB, 0, t);
        auto stage = [&](int kb, int b) {
            constexpr int CH = KI / 8;
#pragma unroll
            for (int i = tid; i < TOK * CH; i += 256) {
                const int tok = i / CH, ch = i % CH, o = srow[tok];
                cp16(&xs[b][tok * XS + ch * 8], X + (o >= 0 ? o : 0) + kb + ch * 8, o >= 0);
            }
            cp_commit();
        };
        stage(0, 0);
        int buf = 0;
#pragma unroll 1
        for (int kb = 0; kb < K; kb += KI) {
            WRaw<1, R> nxt;
            const bool more = kb + KI < K;
            if (more) { stage(kb + KI, buf ^ 1); nxt.load(W, Ws, K, rA, rB, kb + KI, t); cp_wait<1>(); } else cp_wait<0>();
            __syncthreads();
            WFrag<1, R> wf;
            wf.decode(cur);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (c0 + c * 8 >= cnt) break;
                uint32_t xb[R / 2];
                const bf16* xr = &xs[buf][(c * 8 + g) * XS];
#pragma unroll
                for (int i = 0; i < R / 8; i++) {
                    const uint32_t a = (uint32_t)__cvta_generic_to_shared(xr + t * R + 8 * i);
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "r"(a));
                }
#pragma unroll
                for (int s = 0; s < R / 4; s++) mma16816(acc[c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
            }
            __syncthreads();
            if (more) cur = nxt;
            buf ^= 1;
        }
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) tc_tmoe4_g1(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY  tc_tmoe4_impl<1, 32>(ep, ent, nexp, prs, X, Y, bfo); }
extern "C" __global__ void __launch_bounds__(256) tc_tmoe4_g0(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY  tc_tmoe4_impl<0, 32>(ep, ent, nexp, prs, X, Y, bfo); }

// S-stage cp.async pipelined NVFP4 (FMT=1) or NVFP2-Dual-G8 (FMT=2) MoE: grid (N/128, entries) x 256
template <int FMT, int GU, int R, int TOK, int S>
__device__ __forceinline__ void tc_pmoe_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                             const bf16* __restrict__ X, float* __restrict__ Y, int bfo, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 4 * R, TS = R + 8, XS = 4 * TS, CT = TOK / 8;
    constexpr int K = GU ? Q4_D : Q4_MOE_I, NIT = K / KI;
    constexpr int BR = 128, NT = 256;
    constexpr int WRB = FMT == 2 ? KI / 4 : KI / 2;
    constexpr int SRB = FMT == 2 ? KI / 8 : KI / 16;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XB = TOK * XS * 2, STB = WCB + WSB + XB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (nb0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int row_base = GU ? (nb0 % Q4_MOE_I) : nb0;
    const int rA = warp * 16 + g, rB = rA + 8;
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
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            constexpr int CC = WRB / 16;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch = i % CC;
                cp16(base + r * WRB + ch * 16, W + (size_t)(row_base + r) * (FMT == 2 ? K / 4 : K / 2) + (FMT == 2 ? kb / 4 : kb / 2) + ch * 16, true);
            }
            if (tid < BR) {
                const uint8_t* sc = Ws + (size_t)(row_base + tid) * (FMT == 2 ? K / 8 : K / 16) + (FMT == 2 ? kb / 8 : kb / 16);
                if (SRB == 16) cp16(base + WCB + tid * 16, sc, true); else cp8(base + WCB + tid * 8, sc);
            }
            bf16* xb_ = reinterpret_cast<bf16*>(base + WCB + WSB);
            constexpr int CH = KI / 8;
            for (int i = tid; i < TOK * CH; i += NT) {
                const int tok = i / CH, ch = i % CH, o = srow[tok], kk = ch * 8;
                if (tok < ntile * 8) cp16(&xb_[tok * XS + (kk / R) * TS + kk % R], X + (o >= 0 ? o : 0) + kb + kk, o >= 0);
            }
            cp_commit();
        };
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < NIT) stage(i, i); else cp_commit(); }
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + S - 1 < NIT) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
            const uint8_t* base = sm + (it % S) * STB;
            WRaw<FMT, R> w;
            w.load_sm(base, base + WCB, WRB, SRB, rA, rB, t);
            WFrag<FMT, R> wf;
            wf.decode(w);
            const bf16* xbase = reinterpret_cast<const bf16*>(base + WCB + WSB) + t * TS;
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (c >= ntile) break;
                uint32_t xb[R / 2];
#pragma unroll
                for (int i = 0; i < R / 8; i++) {
                    const uint32_t a = (uint32_t)__cvta_generic_to_shared(xbase + (c * 8 + g) * XS + 8 * i);
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "r"(a));
                }
#pragma unroll
                for (int s = 0; s < R / 4; s++) mma16816(acc[c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
    }
}
#define PMOE4(NAME, GU, S) extern "C" __global__ void __launch_bounds__(256) NAME(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t psm[]; tc_pmoe_impl<1, GU, 32, 32, S>(ep, ent, nexp, prs, X, Y, bfo, psm); }
PMOE4(tc_pmoe4_g1_s2, 1, 2) PMOE4(tc_pmoe4_g1_s3, 1, 3)
PMOE4(tc_pmoe4_g0_s2, 0, 2) PMOE4(tc_pmoe4_g0_s3, 0, 3)
#define PMOE2(NAME, GU, S) extern "C" __global__ void __launch_bounds__(256) NAME(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t psm[]; tc_pmoe_impl<2, GU, 32, 32, S>(ep, ent, nexp, prs, X, Y, bfo, psm); }
PMOE2(tc_pmoe2_g1_s2, 1, 2) PMOE2(tc_pmoe2_g1_s3, 1, 3)
PMOE2(tc_pmoe2_g0_s2, 0, 2) PMOE2(tc_pmoe2_g0_s3, 0, 3)

// ---------------- load-time NVFP4 & MXFP8 requant + gather/scatter ----------------
extern "C" __global__ void __launch_bounds__(256) q4_amax(const bf16* __restrict__ W, size_t mstride, int rows, int K, unsigned* __restrict__ amax) { PDL_ENTRY 
    const bf16* w = W + blockIdx.y * mstride;
    const size_t n = (size_t)rows * K;
    float mx = 0.f;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) mx = fmaxf(mx, fabsf(__bfloat162float(w[i])));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) atomicMax(amax + blockIdx.y, __float_as_uint(mx));
}
extern "C" __global__ void q4_quant(const bf16* __restrict__ W, size_t mstride, int rows, int K, const float* __restrict__ gs,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) { PDL_ENTRY 
    const int m = blockIdx.y, r = blockIdx.x, grp = threadIdx.x;
    const bf16* w = W + m * mstride + (size_t)r * K + grp * 16;
    float v[16], a16 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) { v[i] = __bfloat162float(w[i]); a16 = fmaxf(a16, fabsf(v[i])); }
    const float g = gs[m];
    __nv_fp8_e4m3 sb(fminf(a16 / 6.0f / g, 448.0f));
    const float step = float(sb) * g;
    const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const float q = step == 0.f ? 0.f : v[i] / step;
        const float aq = fabsf(q);
        int best = 0; float bd = fabsf(aq - mags[0]);
#pragma unroll
        for (int j = 1; j < 8; j++) { const float d = fabsf(aq - mags[j]); if (d < bd) { bd = d; best = j; } }
        const uint32_t c = best | (q < 0.f ? 8u : 0u);
        if (i < 8) lo |= c << (4 * i); else hi |= c << (4 * (i - 8));
    }
    uint8_t* cp = codes + ((size_t)m * rows + r) * (K / 2) + grp * 8;
    reinterpret_cast<uint2*>(cp)[0] = make_uint2(lo, hi);
    scales[((size_t)m * rows + r) * (K / 16) + grp] = sb.__x;
}
extern "C" __global__ void q2_quant_g32(const bf16* __restrict__ W, int rows, int K, float g,
                                        uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) { PDL_ENTRY
    const int r = blockIdx.x, grp = threadIdx.x;
    if (r >= rows) return;
    const bf16* w = W + (size_t)r * K + grp * 32;
    float v[32], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) { v[i] = __bfloat162float(w[i]); ss += v[i] * v[i]; }
    float s = sqrtf(ss * (1.0f / 32.0f)) * 0.50f;
#pragma unroll
    for (int it = 0; it < 2; it++) {
        float num = 0.f, den = 0.f;
        const float thr = 2.0f * s;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const float av = fabsf(v[i]);
            const float c = av > thr ? 3.0f : 1.0f;
            num += av * c;
            den += c * c;
        }
        s = den > 0.f ? (num / den) : 0.f;
    }
    __nv_fp8_e4m3 sb(fminf(s / g, 448.0f));
    const float thr = 2.0f * float(sb) * g;
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const uint32_t c = (fabsf(v[i]) > thr ? 1u : 0u) | (v[i] < 0.f ? 2u : 0u);
        if (i < 16) lo |= c << (2 * i); else hi |= c << (2 * (i - 16));
    }
    reinterpret_cast<uint2*>(codes + (size_t)r * (K / 4) + grp * 8)[0] = make_uint2(lo, hi);
    scales[(size_t)r * (K / 32) + grp] = sb.__x;
}
extern "C" __global__ void gather_bytes(const uint8_t* __restrict__ src, const int* __restrict__ idx, int rb, uint8_t* __restrict__ dst) { PDL_ENTRY 
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)max(idx[blockIdx.x], 0) * rb);   // negative = "no row" marker
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)blockIdx.x * rb);
    for (int i = threadIdx.x; i < rb / 16; i += blockDim.x) d[i] = s[i];
}
extern "C" __global__ void q8_quant(const bf16* __restrict__ W, int K, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) { PDL_ENTRY 
    const int r = blockIdx.x, grp = threadIdx.x;
    const bf16* w = W + (size_t)r * K + grp * 32;
    float v[32], am = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) { v[i] = __bfloat162float(w[i]); am = fmaxf(am, fabsf(v[i])); }
    int E = -127;
    if (am > 0.f) { int ex; frexpf(am, &ex); E = max(-127, min(127, ex - 1 - 8)); }
    const float inv = exp2f((float)-E);
    uint8_t* cp = codes + (size_t)r * K + grp * 32;
#pragma unroll
    for (int i = 0; i < 32; i++) { __nv_fp8_e4m3 q(v[i] * inv); cp[i] = q.__x; }
    scales[(size_t)r * (K / 32) + grp] = (uint8_t)(E + 127);
}
extern "C" __global__ void scatter_bytes(const uint8_t* __restrict__ src, const int* __restrict__ idx, int rb, uint8_t* __restrict__ dst) { PDL_ENTRY 
    const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)blockIdx.x * rb);
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t)idx[blockIdx.x] * rb);
    for (int i = threadIdx.x; i < rb / 16; i += blockDim.x) d[i] = s[i];
}

// ============================================================================================
// Native Blackwell sm_121a block-scaled MMA kernels (242 TFLOPS MXFP8 + 485 TFLOPS NVFP4)
// ============================================================================================
template <int BID>
__device__ __forceinline__ void mma_mxf8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
template <int TID>
__device__ __forceinline__ void mma_nvf4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %11}, %12, {0, %11};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(TID), "r"(sfb));
}
__device__ __forceinline__ uint32_t cvt_f32x4_e4m3x4(float f0, float f1, float f2, float f3) {
    unsigned short lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t cvt_f32x8_e2m1x8(float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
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
__device__ __forceinline__ void bf16_to_f32x2(uint32_t packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t ue8m0_from_amax(float am, float& inv) {
    if (am <= 0.f) { inv = 0.f; return 127u; }
    uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
    if (u < 1u) u = 1u;
    if (u > 254u) u = 254u;
    inv = __uint_as_float((254u - u) << 23);
    return u;
}
__device__ __forceinline__ uint32_t ldw4(const void* p) {
    uint32_t r;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// Quantize 32 contiguous BF16 values -> 32 E4M3 bytes + 1 UE8M0 scale (1 thread per 32-element group)
__device__ __forceinline__ void quant32_bf16_to_mxf8(const bf16* __restrict__ src, bool valid, uint8_t* dst_q, uint8_t* dst_s) {
    if (!valid) {
        uint4 z = make_uint4(0, 0, 0, 0);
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
        bf16_to_f32x2(x.x, v[8 * i + 0], v[8 * i + 1]);
        bf16_to_f32x2(x.y, v[8 * i + 2], v[8 * i + 3]);
        bf16_to_f32x2(x.z, v[8 * i + 4], v[8 * i + 5]);
        bf16_to_f32x2(x.w, v[8 * i + 6], v[8 * i + 7]);
    }
#pragma unroll
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    float inv;
    const uint32_t sc = ue8m0_from_amax(am, inv);
    uint4 q0, q1;
    q0.x = cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    q0.y = cvt_f32x4_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q0.z = cvt_f32x4_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    q0.w = cvt_f32x4_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    q1.x = cvt_f32x4_e4m3x4(v[16] * inv, v[17] * inv, v[18] * inv, v[19] * inv);
    q1.y = cvt_f32x4_e4m3x4(v[20] * inv, v[21] * inv, v[22] * inv, v[23] * inv);
    q1.z = cvt_f32x4_e4m3x4(v[24] * inv, v[25] * inv, v[26] * inv, v[27] * inv);
    q1.w = cvt_f32x4_e4m3x4(v[28] * inv, v[29] * inv, v[30] * inv, v[31] * inv);
    *reinterpret_cast<uint4*>(dst_q) = q0;
    *reinterpret_cast<uint4*>(dst_q + 16) = q1;
    *dst_s = (uint8_t)sc;
}

// Quantize 16 contiguous BF16 values -> 8 E2M1 bytes + 1 UE4M3 scale (1 thread per 16-element group)
__device__ __forceinline__ void quant16_bf16_to_nvf4(const bf16* __restrict__ src, bool valid, uint8_t* dst_q, uint8_t* dst_s) {
    if (!valid) {
        *reinterpret_cast<uint2*>(dst_q) = make_uint2(0, 0);
        *dst_s = 0u;
        return;
    }
    float v[16];
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint4 x;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src + 8 * i));
        bf16_to_f32x2(x.x, v[8 * i + 0], v[8 * i + 1]);
        bf16_to_f32x2(x.y, v[8 * i + 2], v[8 * i + 3]);
        bf16_to_f32x2(x.z, v[8 * i + 4], v[8 * i + 5]);
        bf16_to_f32x2(x.w, v[8 * i + 6], v[8 * i + 7]);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
    __nv_fp8_e4m3 sb(fminf(am * (1.0f / 6.0f), 448.0f));
    const float sf = float(sb);
    const float inv = sf > 0.f ? (1.0f / sf) : 0.f;
    uint2 q;
    q.x = cvt_f32x8_e2m1x8(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv, v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    q.y = cvt_f32x8_e2m1x8(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv, v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint2*>(dst_q) = q;
    *dst_s = sb.__x;
}

// 4-lane butterfly transpose: converts 16B coalesced ldw16 (kb + 16*t) into exact mma.m16n8k32.mxf8f6f4 operand layout!
__device__ __forceinline__ void t4x4_mxf8(uint4& v, int t) {
    const int p = t & 1;
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, p ? v.x : v.y, 1);
    uint32_t r3 = __shfl_xor_sync(0xffffffffu, p ? v.z : v.w, 1);
    if (p) { v.x = r1; v.z = r3; } else { v.y = r1; v.w = r3; }
    const int q = t >> 1;
    uint32_t s2 = __shfl_xor_sync(0xffffffffu, q ? v.x : v.z, 2);
    uint32_t s3 = __shfl_xor_sync(0xffffffffu, q ? v.y : v.w, 2);
    if (q) { v.x = s2; v.y = s3; } else { v.z = s2; v.w = s3; }
}
// Coalesced 16B X load + on-the-fly MXFP8 quant + 4-lane repack for one 32-elem group [kk..kk+31]
__device__ __forceinline__ void load_quant_x32(const bf16* __restrict__ xp, int kk, int g, int t, uint32_t& b0, uint32_t& b1, uint32_t& sfb) {
    float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f, f4 = 0.f, f5 = 0.f, f6 = 0.f, f7 = 0.f;
    float am = 0.f;
    if (xp) {
        uint4 xv;
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(xp + kk + 8 * t));
        bf16_to_f32x2(xv.x, f0, f1); bf16_to_f32x2(xv.y, f2, f3);
        bf16_to_f32x2(xv.z, f4, f5); bf16_to_f32x2(xv.w, f6, f7);
        am = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                   fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    float inv;
    sfb = ue8m0_from_amax(am, inv);
    const uint32_t e_lo = xp ? cvt_f32x4_e4m3x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv) : 0u;
    const uint32_t e_hi = xp ? cvt_f32x4_e4m3x4(f4 * inv, f5 * inv, f6 * inv, f7 * inv) : 0u;
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
    const uint32_t b0_lo = __shfl_sync(0xffffffffu, e_lo, src0);
    const uint32_t b0_hi = __shfl_sync(0xffffffffu, e_hi, src0);
    const uint32_t b1_lo = __shfl_sync(0xffffffffu, e_lo, src1);
    const uint32_t b1_hi = __shfl_sync(0xffffffffu, e_hi, src1);
    b0 = (t & 1) ? b0_hi : b0_lo;
    b1 = (t & 1) ? b1_hi : b1_lo;
}

// Native MXFP8 x MXFP8 small-M dense GEMM v2: 16B coalesced ldw16 + double-buffered prefetch + 4-lane shuffle + zero weight dequant!
template <int R, int CT>
__device__ __forceinline__ void tc_mxf8_dense_blk(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
                                                  const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
                                                  int N, int K, int M, int bx, int by, int z, int ks) {
    constexpr int KI = 4 * R, NSUB = KI / 32, NP = KI / 64; // NP=1 for R=16 (KI=64), NP=2 for R=32 (KI=128)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (bx * 4 + warp) * 16;
    if (n0 >= N) return;
    const int m0 = by * 8 * CT;
    const int kc = K / ks, k0 = z * kc, k1 = k0 + kc;
    const int rA = min(n0 + g, N - 1), rB = min(n0 + g + 8, N - 1);
    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { const int m = m0 + c * 8 + g; xc[c] = m < M ? X + (size_t)m * ldx : nullptr; }
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    const uint8_t* wA = W + (size_t)rA * K;
    const uint8_t* wB = W + (size_t)rB * K;
    const uint8_t* sP = Ws + (size_t)(t == 0 ? rA : rB) * (K >> 5);
    auto load_w = [&](int kb, uint4* ca, uint4* cb, uint32_t& sfa) {
        sfa = 0u;
        if (t < 2) sfa = (NSUB == 4) ? lds4(sP + (kb >> 5)) : lds2(sP + (kb >> 5));
#pragma unroll
        for (int p = 0; p < NP; p++) {
            ca[p] = ldw16(wA + kb + 64 * p + 16 * t);
            cb[p] = ldw16(wB + kb + 64 * p + 16 * t);
        }
    };
    uint4 ca[NP], cb[NP]; uint32_t sfa;
    load_w(k0, ca, cb, sfa);
    PDL_WAIT;
#pragma unroll 1
    for (int kb = k0; kb < k1; kb += KI) {
        uint4 nca[NP], ncb[NP]; uint32_t nsfa = 0u;
        if (kb + KI < k1) {
            load_w(kb + KI, nca, ncb, nsfa);
#pragma unroll
            for (int c = 0; c < CT; c++) if (xc[c]) asm volatile("prefetch.global.L1 [%0];" :: "l"(xc[c] + kb + KI + 8 * t));
        }
#pragma unroll
        for (int p = 0; p < NP; p++) {
            t4x4_mxf8(ca[p], t);
            t4x4_mxf8(cb[p], t);
            const uint32_t a0_0 = ca[p].x, a1_0 = cb[p].x, a2_0 = ca[p].y, a3_0 = cb[p].y;
            const uint32_t a0_1 = ca[p].z, a1_1 = cb[p].z, a2_1 = ca[p].w, a3_1 = cb[p].w;
            const uint32_t sf0 = (sfa >> (8 * (2 * p))) & 0xffu;
            const uint32_t sf1 = (sfa >> (8 * (2 * p + 1))) & 0xffu;
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                uint32_t b0, b1, sfb;
                load_quant_x32(xc[c], kb + 64 * p, g, t, b0, b1, sfb);
                mma_mxf8<0>(acc[c], a0_0, a1_0, a2_0, a3_0, b0, b1, sf0, sfb);
                load_quant_x32(xc[c], kb + 64 * p + 32, g, t, b0, b1, sfb);
                mma_mxf8<0>(acc[c], a0_1, a1_1, a2_1, a3_1, b0, b1, sf1, sfb);
            }
        }
        if (kb + KI < k1) {
            sfa = nsfa;
#pragma unroll
            for (int p = 0; p < NP; p++) { ca[p] = nca[p]; cb[p] = ncb[p]; }
        }
    }
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}
template <int R, int CT>
__device__ __forceinline__ void tc_mxf8_multi_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 63) / 64;
    tc_mxf8_dense_blk<R, CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
}
#define MX8D(R, CT) \
    extern "C" __global__ void __launch_bounds__(128) tc_mxf8_dense_r##R##_c##CT(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { PDL_LAUNCH; tc_mxf8_dense_blk<R, CT>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z); } \
    extern "C" __global__ void __launch_bounds__(128) tc_mxf8_multi_r##R##_c##CT(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH; tc_mxf8_multi_impl<R, CT>(a, X, ldx, K, M); }
MX8D(16, 1) MX8D(16, 2) MX8D(16, 4) MX8D(16, 8)
MX8D(32, 1) MX8D(32, 2) MX8D(32, 4) MX8D(32, 8)
template <int R, int CT>
__device__ __forceinline__ void tc_multi_mix_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 63) / 64;
    if (mm.fmt == 0) tc_dense_blk<0, R, CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
    else if (mm.fmt == 1) tc_dense_blk<1, R, CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
    else tc_dense_blk<3, R, CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
}
#define TCMIX(R, CT) extern "C" __global__ void __launch_bounds__(128) tc_multi_mix_r##R##_c##CT(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH; \
        tc_multi_mix_impl<R, CT>(a, X, ldx, K, M); }
TCMIX(32, 1) TCMIX(32, 2) TCMIX(32, 4) TCMIX(32, 8)

// Native MXFP8 x MXFP8 S-stage pipelined block-tiled GEMM (242 TFLOPS): 128 N x 64 M x KI
template <int R> struct Mx8PtGeo {
    static constexpr int KI = 4 * R, NSUB = KI / 32, XQS = KI + 16;
    static constexpr int WB = 128 * KI, SB = 128 * 4, XQB = 64 * XQS, XSB = 64 * 4, STB = WB + SB + XQB + XSB;
};
template <int R, int KSI, int S, int EPI = 0>
__device__ __forceinline__ void tc_mxf8_ptiled_blk(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
                                                   const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
                                                   int N, int K, int M, int bx, int by, int z, int ks, uint8_t* sm,
                                                   const bf16* __restrict__ normed = nullptr, bf16* __restrict__ mixed = nullptr) {
    using G = Mx8PtGeo<R>;
    constexpr int KI = G::KI, NSUB = G::NSUB, XQS = G::XQS, CT = 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 128, n0 = nb0 + warp * 16, m0 = by * 64;
    const int kc = K / ks;
    const int zb = KSI ? 0 : z, ze = KSI ? ks : z + 1;
    const int nit_z = kc / KI, nit = (ze - zb) * nit_z;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4], tot[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    PDL_WAIT;
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = (zb + it / nit_z) * kc + (it % nit_z) * KI;
        constexpr int CC = KI / 16;
        for (int i = tid; i < 128 * CC; i += 256) {
            const int r = i / CC, ch = i % CC, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < 128) {
            const int gr = min(nb0 + tid, N - 1);
            const uint8_t* src = Ws + (size_t)gr * (K >> 5) + (kb >> 5);
            uint8_t* dst = base + G::WB + tid * 4;
            if (NSUB == 4) cp4(dst, src);
            else { dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0; dst[3] = 0; }
        }
        uint8_t* xq = base + G::WB + G::SB;
        uint8_t* xs = xq + G::XQB;
        if (tid < 64 * NSUB) {
            const int tok = tid / NSUB, grp = tid % NSUB, m = m0 + tok;
            quant32_bf16_to_mxf8(X + (size_t)(m < M ? m : 0) * ldx + kb + grp * 32, m < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage(i, i); else cp_commit(); }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
        const uint8_t* base = sm + (it % S) * G::STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + G::WB;
        const uint8_t* Xq = Ssm + G::SB;
        const uint8_t* Xs = Xq + G::XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 16 + 4 * t);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 1) mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 2) mma_mxf8<2>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<3>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
        if ((it + 1) % nit_z == 0) {
            const bool first = it + 1 == nit_z;
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int q = 0; q < 4; q++) { tot[c][q] = first ? acc[c][q] : tot[c][q] + acc[c][q]; acc[c][q] = 0.f; }
        }
    }
    cp_wait<0>();
    if (KSI) ks = 1;
    if (EPI == 1) {
        const int s_ = g & 3, q = g >> 2;
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int m = m0 + c * 8 + 2 * t + j;
                    float term = 0.f;
                    if (m < M && n0 < N) {
                        const float u = __bfloat162float(__float2bfloat16_rn(tot[c][2 * h + j] * ws2));
                        const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                        term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d])));
                    }
                    const int base = (lane & ~12);
                    const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                    const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                    if (s_ == 0 && m < M && n0 < N) {
                        float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                        mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                    }
                }
            }
        }
        return;
    }
    __syncthreads();
    float* sY = reinterpret_cast<float*>(sm);
    const float sc = (ks == 1) ? ws2 : 1.0f;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int ln = warp * 16 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lm = c * 8 + 2 * t + j;
                sY[lm * 128 + ln] = tot[c][2 * h + j] * sc;
            }
        }
    }
    __syncthreads();
    const bool y_bf = (ks == 1 && ldy < 0);
    const int ldy_eff = (ks == 1) ? (y_bf ? -ldy : ldy) : N;
    if (y_bf) {
        bf16* Ybf = reinterpret_cast<bf16*>(Y);
        if (nb0 + 128 <= N && ((ldy_eff & 3) == 0)) {
            for (int i = tid; i < 64 * 32; i += 256) {
                const int lm = i >> 5, c4 = i & 31, m = m0 + lm;
                if (m < M) {
                    const float4 fv = *reinterpret_cast<const float4*>(sY + lm * 128 + c4 * 4);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2*>(Ybf + (size_t)m * ldy_eff + nb0 + c4 * 4) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
                }
            }
        } else {
            for (int i = tid; i < 64 * 128; i += 256) {
                const int lm = i >> 7, ln = i & 127, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Ybf[(size_t)m * ldy_eff + n] = __float2bfloat16_rn(sY[lm * 128 + ln]);
            }
        }
    } else {
        float* Yb = (ks == 1) ? Y : (Y + (size_t)z * M * N);
        if (nb0 + 128 <= N && ((ldy_eff & 3) == 0)) {
            for (int i = tid; i < 64 * 32; i += 256) {
                const int lm = i >> 5, c4 = i & 31, m = m0 + lm;
                if (m < M) *reinterpret_cast<float4*>(Yb + (size_t)m * ldy_eff + nb0 + c4 * 4) = *reinterpret_cast<const float4*>(sY + lm * 128 + c4 * 4);
            }
        } else {
            for (int i = tid; i < 64 * 128; i += 256) {
                const int lm = i >> 7, ln = i & 127, m = m0 + lm, n = nb0 + ln;
                if (m < M && n < N) Yb[(size_t)m * ldy_eff + n] = sY[lm * 128 + ln];
            }
        }
    }
}
template <int R, int S>
__device__ __forceinline__ void tc_mxf8_ptmulti_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M, uint8_t* sm) {
    int mb, ny; swizzle_mn(mb, ny);
    int i = 0;
    while (i + 1 < a.nmat && ny >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = ny - mm.b0, nb = (mm.n + 127) / 128;
    tc_mxf8_ptiled_blk<R, 0, S>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, mb, local / nb, mm.ks, sm);
}
#define MX8P(R, S) \
    extern "C" __global__ void __launch_bounds__(256) tc_mxf8_ptiled_r##R##_s##S(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; int mb, nb; swizzle_mn(mb, nb); tc_mxf8_ptiled_blk<R, 0, S>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, nb, mb, blockIdx.z, gridDim.z, ptsm); } \
    extern "C" __global__ void __launch_bounds__(256) tc_mxf8_ptki_r##R##_s##S(const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M, int ks) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; int mb, nb; swizzle_mn(mb, nb); tc_mxf8_ptiled_blk<R, 1, S>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, nb, mb, 0, ks, ptsm); } \
    extern "C" __global__ void __launch_bounds__(256) tc_mxf8_ptmulti_r##R##_s##S(const MultiArgs a, const bf16* X, int ldx, int K, int M) { PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[]; tc_mxf8_ptmulti_impl<R, S>(a, X, ldx, K, M, ptsm); }
MX8P(16, 2) MX8P(16, 3) MX8P(32, 2) MX8P(32, 3)
extern "C" __global__ void __launch_bounds__(256) tc_mxf8_upmix_r16_s2(const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t ptsm[];
    int mb, nb; swizzle_mn(mb, nb);
    tc_mxf8_ptiled_blk<16, 0, 2, 1>(W, Ws, 1.0f, X, Q4_HCR, nullptr, 0, Q4_SD, Q4_HCR, M, nb, mb, 0, 1, ptsm, normed, mixed);
}

// Native NVFP4 x NVFP4 S-stage pipelined MoE (485 TFLOPS): 128 N x 32 TOK x 128 KI
template <int GU, int S>
__device__ __forceinline__ void tc_pmoe4_nv_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                                 const bf16* __restrict__ X, float* __restrict__ Y, int bfo, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 128, TOK = 32, CT = 4, BR = 128, NT = 256;
    constexpr int K = GU ? Q4_D : Q4_MOE_I, NIT = K / KI;
    constexpr int WRB = 64, SRB = 8, XQS = 72;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XQB = TOK * XQS, XSB = TOK * 8, STB = WCB + WSB + XQB + XSB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (nb0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int row_base = GU ? (nb0 % Q4_MOE_I) : nb0;
    const int rA = warp * 16 + g, rB = rA + 8;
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
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            constexpr int CC = WRB / 16;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch = i % CC;
                cp16(base + r * WRB + ch * 16, W + (size_t)(row_base + r) * (K / 2) + kb / 2 + ch * 16, true);
            }
            if (tid < BR) cp8(base + WCB + tid * 8, Ws + (size_t)(row_base + tid) * (K / 16) + kb / 16);
            uint8_t* xq = base + WCB + WSB;
            uint8_t* xs = xq + XQB;
            // 32 tokens x 8 groups of 16 = 256 threads (1 group per thread!)
            const int tok = tid >> 3, grp = tid & 7, o = srow[tok];
            quant16_bf16_to_nvf4(X + (o >= 0 ? o : 0) + kb + grp * 16, o >= 0 && tok < ntile * 8, xq + tok * XQS + grp * 8, xs + tok * 8 + grp);
            cp_commit();
        };
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < NIT) stage(i, i); else cp_commit(); }
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + S - 1 < NIT) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
            const uint8_t* base = sm + (it % S) * STB;
            const uint8_t* Wsm = base;
            const uint8_t* Ssm = base + WCB;
            const uint8_t* Xq = Ssm + WSB;
            const uint8_t* Xs = Xq + XQB;
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(Ssm + (warp * 16 + g + 8 * (t & 1)) * 8 + 4 * (t >> 1));
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (c < ntile) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 8 + 4 * (t >= 1 ? 1 : 0)) : 0u;
            // K=0..63 (TID=0)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS;
                    mma_nvf4<0>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
            // K=64..127 (TID=1)
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 32 + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 32 + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 48 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 48 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS + 32;
                    mma_nvf4<1>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
    }
}
#define PMOE4NV(NAME, GU, S) extern "C" __global__ void __launch_bounds__(256) NAME(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t psm[]; tc_pmoe4_nv_impl<GU, S>(ep, ent, nexp, prs, X, Y, bfo, psm); }
PMOE4NV(tc_pmoe4_nv_g1_s2, 1, 2) PMOE4NV(tc_pmoe4_nv_g1_s3, 1, 3)
PMOE4NV(tc_pmoe4_nv_g0_s2, 0, 2) PMOE4NV(tc_pmoe4_nv_g0_s3, 0, 3)

// Register-paired fused Gate+Up+SwiGLU NVFP4 MoE (2026-12-12):
// Each CTA handles 64 output channels: Wsm[0..63]=gate[nb0..nb0+63], Wsm[64..127]=up[nb0..nb0+63].
// Each warp's rA=ch (gate) and rB=64+ch (up) land in acc[c][0..1] and acc[c][2..3] of the SAME thread,
// enabling bit-exact silu(gate)*up directly into eact with ZERO gu_out DRAM traffic and ZERO moe_swiglu_b!
template <int S>
__device__ __forceinline__ void tc_pmoe4_nv_sw_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
                                                    const bf16* __restrict__ X, bf16* __restrict__ eact, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 128, TOK = 32, CT = 4, BR = 128, NT = 256, K = Q4_D, NIT = K / KI;
    constexpr int WRB = 64, SRB = 8, XQS = 72;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XQB = TOK * XQS, XSB = TOK * 8, STB = WCB + WSB + XQB + XSB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * 64;
    const ExpPtr* E = ep + e;
    const uint8_t *Wg = E->gc, *Wgs = E->gs, *Wu = E->uc, *Wus = E->us;
    const float wg = E->wg, wu = E->wu;
    const int ch = warp * 8 + g;
    const int rA = ch, rB = 64 + ch;
    const int srow_a = (t & 1) ? rB : rA;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK; srow[tid] = row * Q4_D; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            constexpr int CC = WRB / 16;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch4 = i % CC;
                const uint8_t* srcW = (r < 64) ? Wg : Wu;
                const int rr = nb0 + (r & 63);
                cp16(base + r * WRB + ch4 * 16, srcW + (size_t)rr * (K / 2) + kb / 2 + ch4 * 16, true);
            }
            if (tid < BR) {
                const uint8_t* srcS = (tid < 64) ? Wgs : Wus;
                const int rr = nb0 + (tid & 63);
                cp8(base + WCB + tid * 8, srcS + (size_t)rr * (K / 16) + kb / 16);
            }
            uint8_t* xq = base + WCB + WSB;
            uint8_t* xs = xq + XQB;
            const int tok = tid >> 3, grp = tid & 7, o = srow[tok];
            quant16_bf16_to_nvf4(X + (o >= 0 ? o : 0) + kb + grp * 16, o >= 0 && tok < ntile * 8, xq + tok * XQS + grp * 8, xs + tok * 8 + grp);
            cp_commit();
        };
#pragma unroll
        for (int i = 0; i < S - 1; i++) { if (i < NIT) stage(i, i); else cp_commit(); }
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + S - 1 < NIT) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
            const uint8_t* base = sm + (it % S) * STB;
            const uint8_t* Wsm = base;
            const uint8_t* Ssm = base + WCB;
            const uint8_t* Xq = Ssm + WSB;
            const uint8_t* Xs = Xq + XQB;
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(Ssm + srow_a * 8 + 4 * (t >> 1));
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (c < ntile) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 8 + 4 * (t >= 1 ? 1 : 0)) : 0u;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS;
                    mma_nvf4<0>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 32 + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 32 + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 48 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 48 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS + 32;
                    mma_nvf4<1>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const float gv = __bfloat162float(__float2bfloat16_rn(acc[c][j2] * wg));
                    const float uv = __bfloat162float(__float2bfloat16_rn(acc[c][2 + j2] * wu));
                    const float sv = __bfloat162float(__float2bfloat16_rn(gv / (1.0f + expf(-gv)))) * uv;
                    eact[(size_t)row * Q4_ACT_TOT + k * Q4_MOE_I + nb0 + ch] = __float2bfloat16_rn(sv);
                }
            }
        }
    }
}
#define PMOE4NVSW(NAME, S) extern "C" __global__ void __launch_bounds__(256) NAME(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) { \
    PDL_ENTRY extern __shared__ __align__(16) uint8_t psm[]; tc_pmoe4_nv_sw_impl<S>(ep, ent, nexp, prs, X, eact, psm); }
PMOE4NVSW(tc_pmoe4_nv_sw_s2, 2) PMOE4NVSW(tc_pmoe4_nv_sw_s3, 3)

// Conflict-free (WRB=72, XQS=72) TOK=64/128 fused Gate+Up+SwiGLU NVFP4 MoE (TOK=128 reads every expert ONCE at M=4096!)
template <int TOK>
__device__ __forceinline__ void tc_pmoe4_nv_sw_tok_impl(
        const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
        const bf16* __restrict__ X, bf16* __restrict__ eact, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 128, CT = TOK / 8, BR = 128, NT = 256, K = Q4_D, NIT = K / KI, S = 2;
    constexpr int WRB = 64, SRB = 8, XQS = 72, CC = 4;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XQB = TOK * XQS, XSB = TOK * 8, STB = WCB + WSB + XQB + XSB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * 64;
    const ExpPtr* E = ep + e;
    const uint8_t *Wg = E->gc, *Wgs = E->gs, *Wu = E->uc, *Wus = E->us;
    const float wg = E->wg, wu = E->wu;
    const int ch = warp * 8 + g;
    const int rA = ch, rB = 64 + ch;
    const int srow_a = (t & 1) ? rB : rA;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK; srow[tid] = row * Q4_D; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch4 = i % CC;
                const uint8_t* srcW = (r < 64) ? Wg : Wu;
                const int rr = nb0 + (r & 63);
                cp16(base + r * WRB + ch4 * 16, srcW + (size_t)rr * (K / 2) + kb / 2 + ch4 * 16, true);
            }
            if (tid < BR) {
                const uint8_t* srcS = (tid < 64) ? Wgs : Wus;
                const int rr = nb0 + (tid & 63);
                cp8(base + WCB + tid * 8, srcS + (size_t)rr * (K / 16) + kb / 16);
            }
            uint8_t* xq = base + WCB + WSB;
            uint8_t* xs = xq + XQB;
            const int grp = tid & 7;
#pragma unroll
            for (int h = 0; h < TOK / 32; h++) {
                const int tok = (tid >> 3) + h * 32, o = srow[tok];
                quant16_bf16_to_nvf4(X + (o >= 0 ? o : 0) + kb + grp * 16, o >= 0 && tok < ntile * 8, xq + tok * XQS + grp * 8, xs + tok * 8 + grp);
            }
            cp_commit();
        };
        stage(0, 0);
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + 1 < NIT) stage(it + 1, (it + 1) & 1); else cp_commit();
            const uint8_t* base = sm + (it & 1) * STB;
            const uint8_t* Wsm = base;
            const uint8_t* Ssm = base + WCB;
            const uint8_t* Xq = Ssm + WSB;
            const uint8_t* Xs = Xq + XQB;
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(Ssm + srow_a * 8 + 4 * (t >> 1));
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (c < ntile) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 8 + 4 * (t >= 1 ? 1 : 0)) : 0u;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS;
                    mma_nvf4<0>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 32 + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 32 + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 48 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 48 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS + 32;
                    mma_nvf4<1>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const float gv = __bfloat162float(__float2bfloat16_rn(acc[c][j2] * wg));
                    const float uv = __bfloat162float(__float2bfloat16_rn(acc[c][2 + j2] * wu));
                    const float sv = __bfloat162float(__float2bfloat16_rn(gv / (1.0f + __expf(-gv)))) * uv;
                    eact[(size_t)row * Q4_ACT_TOT + k * Q4_MOE_I + nb0 + ch] = __float2bfloat16_rn(sv);
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) tc_pmoe4_nv_sw_t64_s2(
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    tc_pmoe4_nv_sw_tok_impl<64>(ep, ent, nexp, prs, X, eact, sm);
}
extern "C" __global__ void __launch_bounds__(256) tc_pmoe4_nv_sw_t128_s2(
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    tc_pmoe4_nv_sw_tok_impl<128>(ep, ent, nexp, prs, X, eact, sm);
}

// Conflict-free (WRB=72, XQS=72) TOK=64/128 non-atomic Down NVFP4 MoE!
template <int TOK>
__device__ __forceinline__ void tc_pmoe4_nv_g0_tok_impl(
        const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
        const bf16* __restrict__ X, float* __restrict__ Y, int bfo, uint8_t* sm) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 128, CT = TOK / 8, BR = 128, NT = 256, K = Q4_MOE_I, NIT = K / KI, S = 2;
    constexpr int WRB = 64, SRB = 8, XQS = 72, CC = 4;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XQB = TOK * XQS, XSB = TOK * 8, STB = WCB + WSB + XQB + XSB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W = E->dc, *Ws = E->ds;
    const float ws2 = E->wd;
    const int rA = warp * 16 + g, rB = rA + 8;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; srow[tid] = row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch = i % CC;
                cp16(base + r * WRB + ch * 16, W + (size_t)(nb0 + r) * (K / 2) + kb / 2 + ch * 16, true);
            }
            if (tid < BR) cp8(base + WCB + tid * 8, Ws + (size_t)(nb0 + tid) * (K / 16) + kb / 16);
            uint8_t* xq = base + WCB + WSB;
            uint8_t* xs = xq + XQB;
            const int grp = tid & 7;
#pragma unroll
            for (int h = 0; h < TOK / 32; h++) {
                const int tok = (tid >> 3) + h * 32, o = srow[tok];
                quant16_bf16_to_nvf4(X + (o >= 0 ? o : 0) + kb + grp * 16, o >= 0 && tok < ntile * 8, xq + tok * XQS + grp * 8, xs + tok * 8 + grp);
            }
            cp_commit();
        };
        stage(0, 0);
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + 1 < NIT) stage(it + 1, (it + 1) & 1); else cp_commit();
            const uint8_t* base = sm + (it & 1) * STB;
            const uint8_t* Wsm = base;
            const uint8_t* Ssm = base + WCB;
            const uint8_t* Xq = Ssm + WSB;
            const uint8_t* Xs = Xq + XQB;
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(Ssm + (warp * 16 + g + 8 * (t & 1)) * 8 + 4 * (t >> 1));
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (c < ntile) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 8 + 4 * (t >= 1 ? 1 : 0)) : 0u;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS;
                    mma_nvf4<0>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 32 + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 32 + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 48 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 48 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS + 32;
                    mma_nvf4<1>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) tc_pmoe4_nv_g0_t64_s2(
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    tc_pmoe4_nv_g0_tok_impl<64>(ep, ent, nexp, prs, X, Y, bfo, sm);
}
extern "C" __global__ void __launch_bounds__(256) tc_pmoe4_nv_g0_t128_s2(
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    tc_pmoe4_nv_g0_tok_impl<128>(ep, ent, nexp, prs, X, Y, bfo, sm);
}

// TOK=64 (CT=8, S=2, 28 KiB SMEM) Fused Weighted-Atomic Down NVFP4 MoE:
// Eliminates 128 MiB dn_bf [M, 8, 2048] DRAM write+read by accumulating weighted expert outputs directly into moe_acc [M, 2048] f32!
extern "C" __global__ void __launch_bounds__(256) tc_pmoe4_nv_dn_acc_t64_s2(
        const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs,
        const bf16* __restrict__ X, const float* __restrict__ wts, float* __restrict__ moe_acc) {
    PDL_ENTRY extern __shared__ __align__(16) uint8_t sm[];
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int KI = 128, TOK = 64, CT = 8, BR = 128, NT = 256, K = Q4_MOE_I, NIT = K / KI, S = 2;
    constexpr int WRB = 64, SRB = 8, XQS = 72;
    constexpr int WCB = BR * WRB, WSB = BR * SRB, XQB = TOK * XQS, XSB = TOK * 8, STB = WCB + WSB + XQB + XSB;
    __shared__ int srow[TOK];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W = E->dc, *Ws = E->ds;
    const float ws2 = E->wd;
    const int rA = warp * 16 + g, rB = rA + 8;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; srow[tid] = row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int it, int b) {
            uint8_t* base = sm + b * STB;
            const int kb = it * KI;
            constexpr int CC = WRB / 16;
            for (int i = tid; i < BR * CC; i += NT) {
                const int r = i / CC, ch = i % CC;
                cp16(base + r * WRB + ch * 16, W + (size_t)(nb0 + r) * (K / 2) + kb / 2 + ch * 16, true);
            }
            if (tid < BR) cp8(base + WCB + tid * 8, Ws + (size_t)(nb0 + tid) * (K / 16) + kb / 16);
            uint8_t* xq = base + WCB + WSB;
            uint8_t* xs = xq + XQB;
            const int grp = tid & 7;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int tok = (tid >> 3) + h * 32, o = srow[tok];
                quant16_bf16_to_nvf4(X + (o >= 0 ? o : 0) + kb + grp * 16, o >= 0 && tok < ntile * 8, xq + tok * XQS + grp * 8, xs + tok * 8 + grp);
            }
            cp_commit();
        };
        stage(0, 0);
#pragma unroll 1
        for (int it = 0; it < NIT; it++) {
            cp_wait<S - 2>();
            __syncthreads();
            if (it + 1 < NIT) stage(it + 1, (it + 1) & 1); else cp_commit();
            const uint8_t* base = sm + (it & 1) * STB;
            const uint8_t* Wsm = base;
            const uint8_t* Ssm = base + WCB;
            const uint8_t* Xq = Ssm + WSB;
            const uint8_t* Xs = Xq + XQB;
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(Ssm + (warp * 16 + g + 8 * (t & 1)) * 8 + 4 * (t >> 1));
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) sfb[c] = (c < ntile) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 8 + 4 * (t >= 1 ? 1 : 0)) : 0u;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS;
                    mma_nvf4<0>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 32 + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 32 + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * WRB + 48 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * WRB + 48 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint8_t* xr = Xq + (c * 8 + g) * XQS + 32;
                    mma_nvf4<1>(acc[c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 4 * t), *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t), sfa, sfb[c]);
                }
            }
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const float w = wts[row * Q4_NSLOTS + k];
                    const float v0 = __bfloat162float(__float2bfloat16_rn(acc[c][j2] * ws2)) * w;
                    const float v1 = __bfloat162float(__float2bfloat16_rn(acc[c][2 + j2] * ws2)) * w;
                    atomicAdd(&moe_acc[(size_t)row * Q4_D + n0 + g], v0);
                    atomicAdd(&moe_acc[(size_t)row * Q4_D + n0 + g + 8], v1);
                }
            }
        }
    }
}

// ---------------- hc-bench only: tc_mxf8_upmix_r16_s2 with parts switched off ----------------
// abl bits: 1 no normed load, 2 no mixed store, 4 no sigmoid, 8 no mma, 16 no epilogue, 32 no activation quantise, 64 no weight copy.
extern "C" __global__ void __launch_bounds__(256) tc_mxf8_upmix_abl(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X, int M,
                                                                     const bf16* __restrict__ normed, bf16* __restrict__ mixed, int abl) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t sm[];
    int by, bx; swizzle_mn(by, bx);
    using G = Mx8PtGeo<16>;
    constexpr int KI = G::KI, NSUB = G::NSUB, XQS = G::XQS, CT = 8, S = 2, K = Q4_HCR, N = Q4_SD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 128, n0 = nb0 + warp * 16, m0 = by * 64;
    const int nit = K / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    PDL_WAIT;
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = it * KI;
        constexpr int CC = KI / 16;
        if (!(abl & 64)) for (int i = tid; i < 128 * CC; i += 256) {
            const int r = i / CC, ch = i % CC, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < 128) {
            const int gr = min(nb0 + tid, N - 1);
            const uint8_t* src = Ws + (size_t)gr * (K >> 5) + (kb >> 5);
            uint8_t* dst = base + G::WB + tid * 4;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0; dst[3] = 0;
        }
        uint8_t* xq = base + G::WB + G::SB;
        uint8_t* xs = xq + G::XQB;
        if (tid < 64 * NSUB && !(abl & 32)) {
            const int tok = tid / NSUB, grp = tid % NSUB, m = m0 + tok;
            quant32_bf16_to_mxf8(X + (size_t)(m < M ? m : 0) * K + kb + grp * 32, m < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
        cp_commit();
    };
    stage(0, 0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
        const uint8_t* base = sm + (it % S) * G::STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + G::WB;
        const uint8_t* Xq = Ssm + G::SB;
        const uint8_t* Xs = Xq + G::XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
        if (abl & 8) continue;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 16 + 4 * t);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    cp_wait<0>();
    if (abl & 16) { if (tid == 0) mixed[(size_t)m0 * Q4_D + (n0 >> 2)] = __float2bfloat16_rn(acc[0][0]); return; }
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                float term = 0.f;
                if (m < M && n0 < N) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j] * 1.0f));
                    const float sg = (abl & 4) ? u : __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    const float nv = (abl & 1) ? 0.5f : __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d]);
                    term = __bfloat162float(__float2bfloat16_rn(sg * nv));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M && n0 < N) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    if (!(abl & 2)) mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                    else if (a == 12345.678f) mixed[0] = __float2bfloat16_rn(a);
                }
            }
        }
    }
}

// ---------------- FERRITE_HCX bit 1: HC up + gate + mix with the normed tile prefetched ----------------
// Same tile, same mma chain, same epilogue arithmetic as tc_mxf8_upmix_r16_s2. Differences: the 16 KiB of normed
// this CTA gates (64 tokens x 4 streams x 32 d) is requested with cp.async before the first K stage, so its DRAM
// latency overlaps the GEMM instead of following it, and the epilogue reads it from shared memory.
// smem: 2 * Mx8PtGeo<16>::STB + 64 * 4 * 64 bytes. abl is for hc-bench (0 in production).
extern "C" __global__ void __launch_bounds__(256) tc_mxf8_upmix_x1(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X, int M,
                                                                    const bf16* __restrict__ normed, bf16* __restrict__ mixed, int abl) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t sm[];
    int by, bx; swizzle_mn(by, bx);
    using G = Mx8PtGeo<16>;
    constexpr int KI = G::KI, NSUB = G::NSUB, XQS = G::XQS, CT = 8, S = 2, K = Q4_HCR, N = Q4_SD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 128, n0 = nb0 + warp * 16, m0 = by * 64;
    const int nit = K / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    bf16* nsm = reinterpret_cast<bf16*>(sm + S * G::STB);      // [64 tok][4 s][32 d]
    bf16* osm = nsm + 64 * 4 * 32;                              // [64 tok][32 d]
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    PDL_WAIT;
    {
        // 64 tok x 4 streams x 4 pieces of 16 B = 1024 copies, 4 per thread
        const int d0 = nb0 >> 2;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int id = tid + i * 256, tok = id >> 4, s = (id >> 2) & 3, pc = id & 3;
            const int m = m0 + tok;
            cp16(nsm + (tok * 4 + s) * 32 + pc * 8, normed + (size_t)(m < M ? m : 0) * Q4_SD + s * Q4_D + d0 + pc * 8, m < M && !(abl & 1));
        }
        cp_commit();
    }
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = it * KI;
        constexpr int CC = KI / 16;
        for (int i = tid; i < 128 * CC; i += 256) {
            const int r = i / CC, ch = i % CC, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < 128) {
            const int gr = min(nb0 + tid, N - 1);
            const uint8_t* src = Ws + (size_t)gr * (K >> 5) + (kb >> 5);
            uint8_t* dst = base + G::WB + tid * 4;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0; dst[3] = 0;
        }
        uint8_t* xq = base + G::WB + G::SB;
        uint8_t* xs = xq + G::XQB;
        if (tid < 64 * NSUB) {
            const int tok = tid / NSUB, grp = tid % NSUB, m = m0 + tok;
            quant32_bf16_to_mxf8(X + (size_t)(m < M ? m : 0) * K + kb + grp * 32, m < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
        cp_commit();
    };
    stage(0, 0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        // groups committed so far: normed, stage 0..it (+ empty ones); stage `it` must be complete, the normed group
        // is older and therefore complete as well
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
        const uint8_t* base = sm + (it % S) * G::STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + G::WB;
        const uint8_t* Xq = Ssm + G::SB;
        const uint8_t* Xs = Xq + G::XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 16 + 4 * t);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (abl & 8) continue;
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    if (abl & 16) { if (tid == 0) mixed[(size_t)m0 * Q4_D + (n0 >> 2)] = __float2bfloat16_rn(acc[0][0] + __bfloat162float(nsm[0])); return; }
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int dl = warp * 4 + q + 2 * h, d = (nb0 >> 2) + dl;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lm = c * 8 + 2 * t + j, m = m0 + lm;
                float term = 0.f;
                if (m < M && n0 < N) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j] * 1.0f));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(nsm[(lm * 4 + s_) * 32 + dl])));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M && n0 < N) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    if (abl & 32) osm[lm * 32 + dl] = __float2bfloat16_rn(a / 4.0f);
                    else if (!(abl & 2)) mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                    else if (a == 12345.678f) mixed[0] = __float2bfloat16_rn(a);
                }
            }
        }
    }
    if (abl & 32) {
        // mixed tile [64 tok][32 d] staged in shared memory, stored 16 B at a time
        __syncthreads();
        const int tok = tid >> 2, pc = tid & 3, m = m0 + tok;
        if (m < M && !(abl & 2)) *reinterpret_cast<uint4*>(mixed + (size_t)m * Q4_D + (nb0 >> 2) + pc * 8) = *reinterpret_cast<const uint4*>(osm + tok * 32 + pc * 8);
    }
}

// ---------------- FERRITE_MEMX bit 1 (2026-12-12): HC up + gate + mix straight from h ----------------
// tc_mxf8_upmix_x1 with the prefetched tile taken from h instead of a stored normed matrix; the epilogue rebuilds
// normed = bf16(h * rinv[m][s] * (1 + nw[s][d])) (the write-back's expression) before the gate product.
// smem: 2 * Mx8PtGeo<16>::STB + 64*4*64 (h tile) + 64*16 (rinv) + 4*64 (nw tile).
extern "C" __global__ void __launch_bounds__(256) tc_mxf8_upmix_x2(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X, int M,
                                                                    const bf16* __restrict__ hsrc, const float* __restrict__ rinv, const bf16* __restrict__ nw,
                                                                    bf16* __restrict__ mixed) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t sm[];
    int by, bx; swizzle_mn(by, bx);
    using G = Mx8PtGeo<16>;
    constexpr int KI = G::KI, NSUB = G::NSUB, XQS = G::XQS, CT = 8, S = 2, K = Q4_HCR, N = Q4_SD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 128, n0 = nb0 + warp * 16, m0 = by * 64;
    const int nit = K / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    bf16* nsm = reinterpret_cast<bf16*>(sm + S * G::STB);      // [64 tok][4 s][32 d]  (h)
    float* rsm = reinterpret_cast<float*>(nsm + 64 * 4 * 32);  // [64 tok][4 s]
    bf16* wsm = reinterpret_cast<bf16*>(rsm + 64 * 4);         // [4 s][32 d]
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    PDL_WAIT;
    {
        const int d0 = nb0 >> 2;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int id = tid + i * 256, tok = id >> 4, s = (id >> 2) & 3, pc = id & 3;
            const int m = m0 + tok;
            cp16(nsm + (tok * 4 + s) * 32 + pc * 8, hsrc + (size_t)(m < M ? m : 0) * Q4_SD + s * Q4_D + d0 + pc * 8, m < M);
        }
        if (tid < 64) { const int m = m0 + tid; cp16(rsm + tid * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
        if (tid < 16) { const int s = tid >> 2, pc = tid & 3; cp16(wsm + s * 32 + pc * 8, nw + s * Q4_D + d0 + pc * 8, true); }
        cp_commit();
    }
    auto stage = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = it * KI;
        constexpr int CC = KI / 16;
        for (int i = tid; i < 128 * CC; i += 256) {
            const int r = i / CC, ch = i % CC, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < 128) {
            const int gr = min(nb0 + tid, N - 1);
            const uint8_t* src = Ws + (size_t)gr * (K >> 5) + (kb >> 5);
            uint8_t* dst = base + G::WB + tid * 4;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0; dst[3] = 0;
        }
        uint8_t* xq = base + G::WB + G::SB;
        uint8_t* xs = xq + G::XQB;
        if (tid < 64 * NSUB) {
            const int tok = tid / NSUB, grp = tid % NSUB, m = m0 + tok;
            quant32_bf16_to_mxf8(X + (size_t)(m < M ? m : 0) * K + kb + grp * 32, m < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
        cp_commit();
    };
    stage(0, 0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) stage(it + S - 1, (it + S - 1) % S); else cp_commit();
        const uint8_t* base = sm + (it % S) * G::STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + G::WB;
        const uint8_t* Xq = Ssm + G::SB;
        const uint8_t* Xs = Xq + G::XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 16 + 4 * t);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    bf16* osm = reinterpret_cast<bf16*>(sm); // reuse dead GEMM staging SMEM for 16B coalesced uint4 stores!
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int dl = warp * 4 + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lm = c * 8 + 2 * t + j, m = m0 + lm;
                float term = 0.f;
                if (m < M && n0 < N) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-u))));
                    const float hf = __bfloat162float(nsm[(lm * 4 + s_) * 32 + dl]);
                    const float nf = __bfloat162float(__float2bfloat16_rn(hf * rsm[lm * 4 + s_] * (1.0f + __bfloat162float(wsm[s_ * 32 + dl]))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * nf));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M && n0 < N) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    osm[lm * 32 + dl] = __float2bfloat16_rn(a / 4.0f);
                }
            }
        }
    }
    __syncthreads();
    const int tok = tid >> 2, pc = tid & 3, om = m0 + tok;
    if (om < M) *reinterpret_cast<uint4*>(mixed + (size_t)om * Q4_D + (nb0 >> 2) + pc * 8) = *reinterpret_cast<const uint4*>(osm + tok * 32 + pc * 8);
}

// Pre-quantized Xq/Xs + FIFO-overlapped hsrc prefetch MXFP8 upmix (2026-12-12):
// Zero quant32_bf16_to_mxf8 (eliminates 64x redundant quantization!), hsrc streams in parallel with MMA, 2 CTAs/SM!
extern "C" __global__ void __launch_bounds__(256) tc_mxf8_upmix_x3(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
        const uint8_t* __restrict__ Xq_g, const uint8_t* __restrict__ Xs_g, int M,
        const bf16* __restrict__ hsrc, const float* __restrict__ rinv, const bf16* __restrict__ nw,
        bf16* __restrict__ mixed) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t sm[];
    int by, bx; swizzle_mn(by, bx);
    using G = Mx8PtGeo<16>;
    constexpr int KI = G::KI, NSUB = G::NSUB, XQS = G::XQS, CT = 8, S = 2, K = Q4_HCR, N = Q4_SD;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 128, n0 = nb0 + warp * 16, m0 = by * 64;
    const int nit = K / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    bf16* nsm = reinterpret_cast<bf16*>(sm + S * G::STB);      // [64 tok][4 s][32 d]  (h)
    float* rsm = reinterpret_cast<float*>(nsm + 64 * 4 * 32);  // [64 tok][4 s]
    bf16* wsm = reinterpret_cast<bf16*>(rsm + 64 * 4);         // [4 s][32 d]
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = it * KI;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = tid + j * 256;
            const int r = i >> 2, ch = i & 3, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ch * 16, W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < 128) {
            const int gr = min(nb0 + tid, N - 1);
            const uint8_t* src = Ws + (size_t)gr * (K >> 5) + (kb >> 5);
            uint8_t* dst = base + G::WB + tid * 4;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0; dst[3] = 0;
        }
    };
    auto stage_x = [&](int it, int b) {
        uint8_t* base = sm + b * G::STB;
        const int kb = it * KI;
        uint8_t* xq = base + G::WB + G::SB;
        uint8_t* xs = xq + G::XQB;
        // 64 tok * 4 chunks of 16B = 256 cp16 -> 1 cp16/thread (100% L2-resident!)
        const int tok = tid >> 2, ch = tid & 3, m = m0 + tok;
        cp16(xq + tok * XQS + ch * 16, Xq_g + (size_t)(m < M ? m : 0) * K + kb + ch * 16, m < M);
        if (tid < 64) {
            const int ms = m0 + tid;
            uint8_t* dst = xs + tid * 4;
            if (ms < M) {
                const uint8_t* src = Xs_g + (size_t)ms * 8 + (kb >> 5);
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = 127; dst[3] = 127;
            } else {
                *reinterpret_cast<uint32_t*>(dst) = 0x7f7f7f7fu;
            }
        }
    };
    // Prefetch W[0] BEFORE PDL_WAIT to overlap with hc_act_mx8 tail!
    stage_w(0, 0);
    PDL_WAIT;
    stage_x(0, 0);
    cp_commit();
    // Prefetch hsrc/rinv/nw as a separate FIFO group right after stage(0) -> streams while it=0 & it=1 MMA run!
    {
        const int d0 = nb0 >> 2;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int id = tid + i * 256, tok = id >> 4, s = (id >> 2) & 3, pc = id & 3;
            const int m = m0 + tok;
            cp16(nsm + (tok * 4 + s) * 32 + pc * 8, hsrc + (size_t)(m < M ? m : 0) * Q4_SD + s * Q4_D + d0 + pc * 8, m < M);
        }
        if (tid < 64) { const int m = m0 + tid; cp16(rsm + tid * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
        if (tid < 16) { const int s = tid >> 2, pc = tid & 3; cp16(wsm + s * 32 + pc * 8, nw + s * Q4_D + d0 + pc * 8, true); }
        cp_commit();
    }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        if (it == 0) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();
        if (it + 1 < nit) { stage_w(it + 1, (it + 1) & 1); stage_x(it + 1, (it + 1) & 1); cp_commit(); }
        const uint8_t* base = sm + (it & 1) * G::STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + G::WB;
        const uint8_t* Xq = Ssm + G::SB;
        const uint8_t* Xs = Xq + G::XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 4 * t);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 4 * t);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + sub * 32 + 16 + 4 * t);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + sub * 32 + 16 + 4 * t);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    bf16* osm = reinterpret_cast<bf16*>(sm);
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int dl = warp * 4 + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int lm = c * 8 + 2 * t + j, m = m0 + lm;
                float term = 0.f;
                if (m < M && n0 < N) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-u))));
                    const float hf = __bfloat162float(nsm[(lm * 4 + s_) * 32 + dl]);
                    const float nf = __bfloat162float(__float2bfloat16_rn(hf * rsm[lm * 4 + s_] * (1.0f + __bfloat162float(wsm[s_ * 32 + dl]))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * nf));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M && n0 < N) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    osm[lm * 32 + dl] = __float2bfloat16_rn(a / 4.0f);
                }
            }
        }
    }
    __syncthreads();
    const int tok = tid >> 2, pc = tid & 3, om = m0 + tok;
    if (om < M) *reinterpret_cast<uint4*>(mixed + (size_t)om * Q4_D + (nb0 >> 2) + pc * 8) = *reinterpret_cast<const uint4*>(osm + tok * 32 + pc * 8);
}

// ============================================================================================================
// 512-Byte Coalesced Full-Warp Streaming Small-M GEMM & MoE Kernels (M <= 16, 2026-12-12)
// Each warp (32 lanes) owns 1 output row and streams 512 contiguous elements per K-step (4 full 128B cache
// lines for MXFP8, 2 full 128B cache lines for NVFP4, 8 full 128B cache lines for BF16) with double-buffered
// register prefetch, zero-bank-conflict swizzled SMEM sX, native Blackwell FP8/FP4->FP16 unpack, and zero
// split-K for N >= 384 (targets ~225+ GB/s on GB10 LPDDR5X vs ~140 GB/s in 4-thread-per-row MMA).
// ============================================================================================================
__device__ __forceinline__ int warp_swz(int idx) { return idx ^ ((idx >> 3) & 1); }
__device__ __forceinline__ float warp_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void warp_fma4(float& acc, float w0, float w1, float w2, float w3, uint32_t x01, uint32_t x23) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x01));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x23));
    acc = fmaf(w0, a0.x, acc); acc = fmaf(w1, a0.y, acc);
    acc = fmaf(w2, a1.x, acc); acc = fmaf(w3, a1.y, acc);
}
__device__ __forceinline__ void warp_unpack_mx8_4(uint32_t word, float sc, float& w0, float& w1, float& w2, float& w3) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(word & 0xffffu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(word >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
    w0 = f0.x * sc; w1 = f0.y * sc; w2 = f1.x * sc; w3 = f1.y * sc;
}
__device__ __forceinline__ void warp_unpack_fp4_4(uint32_t u16, float sc, float& w0, float& w1, float& w2, float& w3) {
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(u16 & 0xffu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((u16 >> 8) & 0xffu), __NV_E2M1);
    const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
    w0 = f0.x * sc; w1 = f0.y * sc; w2 = f1.x * sc; w3 = f1.y * sc;
}
__device__ __forceinline__ void warp_unpack_bf16_4(uint32_t u0, uint32_t u1, float& w0, float& w1, float& w2, float& w3) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
}
__device__ __forceinline__ float warp_load_mx8_sc(const uint8_t* Ws_row, int kb, int lane) {
    uint4 sc16 = make_uint4(0u, 0u, 0u, 0u);
    if (lane == 0) sc16 = ldw16(Ws_row + (kb >> 5));
    const int grp = lane >> 1; // 0..15
    const uint32_t sx = __shfl_sync(0xffffffffu, sc16.x, 0);
    const uint32_t sy = __shfl_sync(0xffffffffu, sc16.y, 0);
    const uint32_t sz = __shfl_sync(0xffffffffu, sc16.z, 0);
    const uint32_t sw = __shfl_sync(0xffffffffu, sc16.w, 0);
    const uint32_t word = (grp < 8) ? ((grp < 4) ? sx : sy) : ((grp < 12) ? sz : sw);
    const uint32_t sb = (word >> (8 * (grp & 3))) & 0xffu;
    return __uint_as_float(sb << 23);
}
__device__ __forceinline__ float warp_load_fp4_sc(const uint8_t* Ws_row, int kb, int lane) {
    uint4 sc16 = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 2) sc16 = ldw16(Ws_row + (kb >> 4) + 16 * lane);
    const int src = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    const int idx = lane & 15;
    const uint32_t sx = __shfl_sync(0xffffffffu, sc16.x, src);
    const uint32_t sy = __shfl_sync(0xffffffffu, sc16.y, src);
    const uint32_t sz = __shfl_sync(0xffffffffu, sc16.z, src);
    const uint32_t sw = __shfl_sync(0xffffffffu, sc16.w, src);
    const uint32_t word = (idx < 8) ? ((idx < 4) ? sx : sy) : ((idx < 12) ? sz : sw);
    return e4m3v((word >> (8 * (idx & 3))) & 0xffu);
}

template <int FMT, int M_MAX>
__device__ __forceinline__ void tc_warp_dense_blk(uint4 (*sX)[64], const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int N, int K, int M, int bx, int z, int ks) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = bx * 8 + warp;
    const int kc = K / ks, k0 = z * kc, k1 = k0 + kc;
    const bool valid_r = r < N;
    float acc[M_MAX];
#pragma unroll
    for (int m = 0; m < M_MAX; m++) acc[m] = 0.f;
    const uint8_t* wr = valid_r ? (FMT == 3 ? W + (size_t)r * K : (FMT == 1 ? W + (size_t)r * (K >> 1) : W + (size_t)r * K * 2)) : nullptr;
    const uint8_t* wsr = valid_r ? (FMT == 3 ? Ws + (size_t)r * (K >> 5) : (FMT == 1 ? Ws + (size_t)r * (K >> 4) : nullptr)) : nullptr;
    const int sx_idx0 = warp_swz(2 * lane), sx_idx1 = warp_swz(2 * lane + 1);
    const int tot_u4 = M * 64;
    // Prefetch first K-chunk of weights
    uint4 cw0 = make_uint4(0u, 0u, 0u, 0u), cw1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 cw4 = make_uint2(0u, 0u);
    float csc = 0.f;
    if (valid_r && k0 < k1) {
        if (FMT == 3) { cw0 = ldw16(wr + k0 + 16 * lane); csc = warp_load_mx8_sc(wsr, k0, lane); }
        else if (FMT == 1) { cw4 = ldw8(wr + (k0 >> 1) + 8 * lane); csc = warp_load_fp4_sc(wsr, k0, lane); }
        else { cw0 = ldw16(wr + (size_t)(k0 + 16 * lane) * 2); cw1 = ldw16(wr + (size_t)(k0 + 16 * lane + 8) * 2); }
    }
    PDL_WAIT;
#pragma unroll 1
    for (int kb = k0; kb < k1; kb += 512) {
        for (int i = tid; i < tot_u4; i += 256) {
            const int mm = i >> 6, c = i & 63;
            uint4 xv;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)mm * ldx + kb + c * 8));
            sX[mm][warp_swz(c)] = xv;
        }
        __syncthreads();
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
        uint2 nw4 = make_uint2(0u, 0u);
        float nsc = 0.f;
        const bool has_nxt = valid_r && (kb + 512 < k1);
        if (has_nxt) {
            if (FMT == 3) { nw0 = ldw16(wr + kb + 512 + 16 * lane); nsc = warp_load_mx8_sc(wsr, kb + 512, lane); }
            else if (FMT == 1) { nw4 = ldw8(wr + ((kb + 512) >> 1) + 8 * lane); nsc = warp_load_fp4_sc(wsr, kb + 512, lane); }
            else { nw0 = ldw16(wr + (size_t)(kb + 512 + 16 * lane) * 2); nw1 = ldw16(wr + (size_t)(kb + 512 + 16 * lane + 8) * 2); }
        }
        if (valid_r) {
            // 4-element streaming unpack: keeps only 4 live weight regs instead of 16 -> max SM occupancy at M=4..12!
            const uint32_t* sXp = reinterpret_cast<const uint32_t*>(&sX[0][0]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float w0, w1, w2, w3;
                if (FMT == 3) {
                    const uint32_t wq = (q == 0) ? cw0.x : ((q == 1) ? cw0.y : ((q == 2) ? cw0.z : cw0.w));
                    warp_unpack_mx8_4(wq, csc, w0, w1, w2, w3);
                } else if (FMT == 1) {
                    const uint32_t u16 = (q < 2) ? (cw4.x >> (16 * q)) : (cw4.y >> (16 * (q - 2)));
                    warp_unpack_fp4_4(u16, csc, w0, w1, w2, w3);
                } else {
                    const uint32_t u0 = (q == 0) ? cw0.x : ((q == 1) ? cw0.z : ((q == 2) ? cw1.x : cw1.z));
                    const uint32_t u1 = (q == 0) ? cw0.y : ((q == 1) ? cw0.w : ((q == 2) ? cw1.y : cw1.w));
                    warp_unpack_bf16_4(u0, u1, w0, w1, w2, w3);
                }
                const int idx = (q < 2) ? sx_idx0 : sx_idx1;
                const int sub = (q & 1) * 2;
#pragma unroll
                for (int m = 0; m < M_MAX; m++) {
                    if (m < M) {
                        const uint2 x2 = *reinterpret_cast<const uint2*>(sXp + (m * 64 + idx) * 4 + sub);
                        warp_fma4(acc[m], w0, w1, w2, w3, x2.x, x2.y);
                    }
                }
            }
        }
        cw0 = nw0; cw1 = nw1; cw4 = nw4; csc = nsc;
        __syncthreads();
    }
    if (!valid_r) return;
#pragma unroll
    for (int m = 0; m < M_MAX; m++) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) {
                if (ks == 1) {
                    const float sv = v * ws2;
                    if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + r] = __float2bfloat16_rn(sv);
                    else Y[(size_t)m * ldy + r] = sv;
                } else {
                    Y[((size_t)z * M + m) * N + r] = v;
                }
            }
        }
    }
}

#define TCWD(FMT, MM) extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_dense_f##FMT##_m##MM( \
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { \
    PDL_LAUNCH; __shared__ __align__(16) uint4 sX[MM][64]; \
    tc_warp_dense_blk<FMT, MM>(sX, W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y); }
TCWD(0, 1) TCWD(0, 4) TCWD(0, 8) TCWD(0, 12) TCWD(0, 16) TCWD(0, 24) TCWD(0, 32)
TCWD(1, 1) TCWD(1, 4) TCWD(1, 8) TCWD(1, 12) TCWD(1, 16) TCWD(1, 24) TCWD(1, 32)
TCWD(3, 1) TCWD(3, 4) TCWD(3, 8) TCWD(3, 12) TCWD(3, 16) TCWD(3, 24) TCWD(3, 32)

template <int MM>
__device__ __forceinline__ void tc_warp_multi_mix_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    __shared__ __align__(16) uint4 sX[MM][64];
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 7) / 8;
    if (mm.fmt == 0) tc_warp_dense_blk<0, MM>(sX, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, local / nb, mm.ks);
    else if (mm.fmt == 1) tc_warp_dense_blk<1, MM>(sX, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, local / nb, mm.ks);
    else tc_warp_dense_blk<3, MM>(sX, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, local / nb, mm.ks);
}
#define TCWM(MM) extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_multi_mix_m##MM( \
        const MultiArgs a, const bf16* X, int ldx, int K, int M) { \
    PDL_LAUNCH; tc_warp_multi_mix_impl<MM>(a, X, ldx, K, M); }
TCWM(1) TCWM(4) TCWM(8) TCWM(12) TCWM(16) TCWM(24) TCWM(32)

// Full-warp 256B coalesced streaming NVFP4 MoE Gate+Up+SwiGLU for small M (M <= 16).
// grid (64, ny, 1) x 256: each warp owns 1 output row r in 0..511 of BOTH gate and up, writes SwiGLU directly into eact [M, 8, 512] bf16!
template <int C_MAX>
__device__ __forceinline__ void tc_warp_moe4_gu_sw_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, bf16* __restrict__ eact) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint4 sX[C_MAX][64];
    __shared__ int s_rows[C_MAX], s_ks[C_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int r = blockIdx.x * 8 + warp;
    const ExpPtr* E = ep + e;
    const uint8_t* wg_row = E->gc + (size_t)r * (Q4_D >> 1);
    const uint8_t* wgs_row = E->gs + (size_t)r * (Q4_D >> 4);
    const uint8_t* wu_row = E->uc + (size_t)r * (Q4_D >> 1);
    const uint8_t* wus_row = E->us + (size_t)r * (Q4_D >> 4);
    const float sc_g = E->wg, sc_u = E->wu;
    const int sx_idx0 = warp_swz(2 * lane), sx_idx1 = warp_swz(2 * lane + 1);
    for (int c0 = 0; c0 < cnt; c0 += C_MAX) {
        const int nc = min(C_MAX, cnt - c0);
        if (tid < C_MAX) {
            if (tid < nc) { const int p = prs[start + c0 + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
            else { s_rows[tid] = 0; s_ks[tid] = 0; }
        }
        __syncthreads();
        float ag[C_MAX], au[C_MAX];
#pragma unroll
        for (int c = 0; c < C_MAX; c++) { ag[c] = 0.f; au[c] = 0.f; }
        uint2 cg = ldw8(wg_row + 8 * lane), cu = ldw8(wu_row + 8 * lane);
        float csg = warp_load_fp4_sc(wgs_row, 0, lane), csu = warp_load_fp4_sc(wus_row, 0, lane);
        const int tot_u4 = nc * 64;
#pragma unroll
        for (int kb = 0; kb < Q4_D; kb += 512) {
            for (int i = tid; i < tot_u4; i += 256) {
                const int cc = i >> 6, col = i & 63;
                uint4 xv;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)s_rows[cc] * Q4_D + kb + col * 8));
                sX[cc][warp_swz(col)] = xv;
            }
            __syncthreads();
            uint2 ng = make_uint2(0u, 0u), nu = make_uint2(0u, 0u);
            float nsg = 0.f, nsu = 0.f;
            if (kb + 512 < Q4_D) {
                ng = ldw8(wg_row + ((kb + 512) >> 1) + 8 * lane);
                nu = ldw8(wu_row + ((kb + 512) >> 1) + 8 * lane);
                nsg = warp_load_fp4_sc(wgs_row, kb + 512, lane);
                nsu = warp_load_fp4_sc(wus_row, kb + 512, lane);
            }
            const uint32_t* sXp = reinterpret_cast<const uint32_t*>(&sX[0][0]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                const uint32_t ug = (q < 2) ? (cg.x >> (16 * q)) : (cg.y >> (16 * (q - 2)));
                const uint32_t uu = (q < 2) ? (cu.x >> (16 * q)) : (cu.y >> (16 * (q - 2)));
                warp_unpack_fp4_4(ug, csg, wg0, wg1, wg2, wg3);
                warp_unpack_fp4_4(uu, csu, wu0, wu1, wu2, wu3);
                const int idx = (q < 2) ? sx_idx0 : sx_idx1;
                const int sub = (q & 1) * 2;
#pragma unroll
                for (int c = 0; c < C_MAX; c++) {
                    if (c < nc) {
                        const uint2 x2 = *reinterpret_cast<const uint2*>(sXp + (c * 64 + idx) * 4 + sub);
                        warp_fma4(ag[c], wg0, wg1, wg2, wg3, x2.x, x2.y);
                        warp_fma4(au[c], wu0, wu1, wu2, wu3, x2.x, x2.y);
                    }
                }
            }
            cg = ng; cu = nu; csg = nsg; csu = nsu;
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < C_MAX; c++) {
            if (c < nc) {
                float vg = ag[c], vu = au[c];
                vg += __shfl_xor_sync(0xffffffffu, vg, 16); vu += __shfl_xor_sync(0xffffffffu, vu, 16);
                vg += __shfl_xor_sync(0xffffffffu, vg, 8);  vu += __shfl_xor_sync(0xffffffffu, vu, 8);
                vg += __shfl_xor_sync(0xffffffffu, vg, 4);  vu += __shfl_xor_sync(0xffffffffu, vu, 4);
                vg += __shfl_xor_sync(0xffffffffu, vg, 2);  vu += __shfl_xor_sync(0xffffffffu, vu, 2);
                vg += __shfl_xor_sync(0xffffffffu, vg, 1);  vu += __shfl_xor_sync(0xffffffffu, vu, 1);
                if (lane == 0) {
                    const float g = warp_bfr(vg * sc_g), u = warp_bfr(vu * sc_u);
                    eact[(size_t)s_rows[c] * Q4_ACT_TOT + s_ks[c] * Q4_MOE_I + r] = __float2bfloat16_rn(warp_bfr(g / (1.0f + __expf(-g))) * u);
                }
            }
        }
        if (c0 + C_MAX < cnt) __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe4_gu_sw_c1(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) {
    PDL_ENTRY tc_warp_moe4_gu_sw_impl<1>(ep, ent, nexp, prs, X, eact);
}
extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe4_gu_sw_c8(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) {
    PDL_ENTRY tc_warp_moe4_gu_sw_impl<8>(ep, ent, nexp, prs, X, eact);
}

// Full-warp 1-shot 256B coalesced streaming NVFP4 MoE Down projection for small M (K=512 -> ZERO K-loop!).
// grid (256, ny, 1) x 256: each warp reads 1 full K=512 row in ONE 256B coalesced transaction!
template <int C_MAX>
__device__ __forceinline__ void tc_warp_moe4_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint4 sX[C_MAX][64];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int r = blockIdx.x * 8 + warp;
    const ExpPtr* E = ep + e;
    const uint2 cw = ldw8(E->dc + (size_t)r * (Q4_MOE_I >> 1) + 8 * lane);
    const float csc = warp_load_fp4_sc(E->ds + (size_t)r * (Q4_MOE_I >> 4), 0, lane);
    const float sc_d = E->wd;
    const int sx_idx0 = warp_swz(2 * lane), sx_idx1 = warp_swz(2 * lane + 1);
    const uint32_t* sXp = reinterpret_cast<const uint32_t*>(&sX[0][0]);
    for (int c0 = 0; c0 < cnt; c0 += C_MAX) {
        const int nc = min(C_MAX, cnt - c0);
        int rows[C_MAX], ks_[C_MAX];
#pragma unroll
        for (int c = 0; c < C_MAX; c++) {
            if (c < nc) { const int p = prs[start + c0 + c]; rows[c] = p / Q4_TOPK; ks_[c] = p % Q4_TOPK; }
            else { rows[c] = 0; ks_[c] = 0; }
        }
        const int tot_u4 = nc * 64;
        for (int i = tid; i < tot_u4; i += 256) {
            const int cc = i >> 6, col = i & 63;
            uint4 xv;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)rows[cc] * Q4_ACT_TOT + ks_[cc] * Q4_MOE_I + col * 8));
            sX[cc][warp_swz(col)] = xv;
        }
        __syncthreads();
        float acc[C_MAX];
#pragma unroll
        for (int c = 0; c < C_MAX; c++) acc[c] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float w0, w1, w2, w3;
            const uint32_t u16 = (q < 2) ? (cw.x >> (16 * q)) : (cw.y >> (16 * (q - 2)));
            warp_unpack_fp4_4(u16, csc, w0, w1, w2, w3);
            const int idx = (q < 2) ? sx_idx0 : sx_idx1;
            const int sub = (q & 1) * 2;
#pragma unroll
            for (int c = 0; c < C_MAX; c++) {
                if (c < nc) {
                    const uint2 x2 = *reinterpret_cast<const uint2*>(sXp + (c * 64 + idx) * 4 + sub);
                    warp_fma4(acc[c], w0, w1, w2, w3, x2.x, x2.y);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < C_MAX; c++) {
            if (c < nc) {
                float v = acc[c];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    const size_t yb = ((size_t)rows[c] * (bfo ? Q4_TOPK : Q4_NSLOTS) + ks_[c]) * Q4_D + r;
                    ysto(Y, yb, v * sc_d, bfo);
                }
            }
        }
        if (c0 + C_MAX < cnt) __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe4_dn_c1(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY tc_warp_moe4_dn_impl<1>(ep, ent, nexp, prs, X, Y, bfo);
}
extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe4_dn_c8(const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) {
    PDL_ENTRY tc_warp_moe4_dn_impl<8>(ep, ent, nexp, prs, X, Y, bfo);
}

// ============================================================================================================
// Triple-Buffered 128B-Coalesced SMEM-Transpose Native MXFP8 Tensor Core Small-M GEMM (M = 7..16, 2026-12-12)
// 2 warps (64 threads) = 32 output rows/CTA, KI=128 (4x mma.m16n8k32.mxf8), S=3 triple-buffered cp.async!
// Only ~16-20 KiB SMEM -> 5-6 CTAs/SM, 15-18 concurrent 128B cache-line DRAM streams/SM, PDL weight-prefetch overlap!
// ============================================================================================================
template <int CT, int BR = 32, int S = 3>
__device__ __forceinline__ void tc_csm_mx8_blk(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
        int N, int K, int M, int bx, int z, int ks) {
    constexpr int KI = 128, NSUB = 4, XQS = 144, TM = 8 * CT, NT = (BR / 16) * 32;
    constexpr int WB = BR * KI, SB = BR * 4, XQB = TM * XQS, XSB = TM * 4, STB = WB + SB + XQB + XSB;
    __shared__ __align__(16) uint8_t sm[S * STB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * BR, n0 = nb0 + warp * 16;
    const int kc = K / ks, k0 = z * kc, nit = kc / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * STB;
        const int kb = k0 + it * KI;
        // BR rows * 8 chunks of 16B -> 4 cp16/thread (100% 128B full-cache-line coalesced, XOR-swizzled for 0 bank conflicts!)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * NT;
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            cp16(base + r * KI + ((ch ^ (r & 7)) << 4), W + (size_t)gr * K + kb + ch * 16, true);
        }
        if (tid < BR) {
            const int gr = min(nb0 + tid, N - 1);
            cp4(base + WB + tid * 4, Ws + (size_t)gr * (K >> 5) + (kb >> 5));
        }
    };
    auto stage_x = [&](int it, int b) {
        uint8_t* base = sm + b * STB;
        const int kb = k0 + it * KI;
        uint8_t* xq = base + WB + SB;
        uint8_t* xs = xq + XQB;
        if (tid < TM * NSUB) {
            const int tok = tid >> 2, grp = tid & 3;
            quant32_bf16_to_mxf8(X + (size_t)(tok < M ? tok : 0) * ldx + kb + grp * 32, tok < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
    };
    // Overlap initial weight DRAM fetches with upstream kernel tail under PDL, then wait before reading X!
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage_w(i, i); cp_commit(); }
    PDL_WAIT;
#pragma unroll
    for (int i = 0; i < S - 1; i++) { if (i < nit) stage_x(i, i); }
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) { stage_w(it + S - 1, (it + S - 1) % S); stage_x(it + S - 1, (it + S - 1) % S); }
        cp_commit();
        const uint8_t* base = sm + (it % S) * STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + WB;
        const uint8_t* Xq = Ssm + SB;
        const uint8_t* Xs = Xq + XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const int o0 = (((sub * 2) ^ g) << 4) + 4 * t;
            const int o1 = (((sub * 2 + 1) ^ g) << 4) + 4 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + o0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + o0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + o1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + o1);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 1) mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 2) mma_mxf8<2>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<3>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    cp_wait<0>();
    if (n0 >= N) return;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(64, 6) tc_csm_mx8_c1(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_blk<1, 32, 3>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
extern "C" __global__ void __launch_bounds__(64, 5) tc_csm_mx8_c2(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_blk<2, 32, 3>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_mx8_b64_c1(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_blk<1, 64, 2>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_mx8_b64_c2(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_blk<2, 64, 2>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
template <int CT, int BR = 32, int S = 3>
__device__ __forceinline__ void tc_csm_mx8_multi_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + BR - 1) / BR;
    tc_csm_mx8_blk<CT, BR, S>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, local / nb, mm.ks);
}
extern "C" __global__ void __launch_bounds__(64, 6) tc_csm_mx8_multi_c1(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_multi_impl<1, 32, 3>(a, X, ldx, K, M);
}
extern "C" __global__ void __launch_bounds__(64, 5) tc_csm_mx8_multi_c2(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_multi_impl<2, 32, 3>(a, X, ldx, K, M);
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_mx8_b64_multi_c1(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_multi_impl<1, 64, 2>(a, X, ldx, K, M);
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_mx8_b64_multi_c2(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_mx8_multi_impl<2, 64, 2>(a, X, ldx, K, M);
}

// Coalesced SMEM-Pipelined Native-MXFP8 Small-M HC Upmix (M = 1..16, K = 256 = 2x KI=128, BR = 64, 4 warps = 128 threads, 0 bank conflicts!)
// Replaces uncoalesced BF16-dequant tc_upmix_f3_c{1,2} -> saturates DRAM BW on all 81 HC upmixes! grid (128, 1) x 128.
template <int CT>
__device__ __forceinline__ void tc_csm_upmix_mx8_impl(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X,
        int M, const bf16* __restrict__ normed, bf16* __restrict__ mixed) {
    constexpr int BR = 64, KI = 128, NSUB = 4, S = 2, XQS = 144, TM = 8 * CT, NT = 128;
    constexpr int WB = BR * KI, SB = BR * 4, XQB = TM * XQS, XSB = TM * 4, STB = WB + SB + XQB + XSB;
    __shared__ __align__(16) uint8_t sm[S * STB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it) {
        uint8_t* base = sm + it * STB;
        const int kb = it * KI;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * NT;
            const int r = i >> 3, ch = i & 7;
            cp16(base + r * KI + ((ch ^ (r & 7)) << 4), W + (size_t)(nb0 + r) * Q4_HCR + kb + ch * 16, true);
        }
        if (tid < BR) cp4(base + WB + tid * 4, Ws + (size_t)(nb0 + tid) * (Q4_HCR >> 5) + it * 4);
    };
    auto stage_x = [&](int it) {
        uint8_t* base = sm + it * STB;
        const int kb = it * KI;
        uint8_t* xq = base + WB + SB;
        uint8_t* xs = xq + XQB;
        if (tid < TM * NSUB) {
            const int tok = tid >> 2, grp = tid & 3;
            quant32_bf16_to_mxf8(X + (size_t)(tok < M ? tok : 0) * Q4_HCR + kb + grp * 32, tok < M, xq + tok * XQS + grp * 32, xs + tok * 4 + grp);
        }
    };
    stage_w(0); cp_commit();
    PDL_WAIT;
    stage_x(0);
    stage_w(1); stage_x(1); cp_commit();
#pragma unroll
    for (int it = 0; it < 2; it++) {
        if (it == 0) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();
        const uint8_t* base = sm + it * STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + WB;
        const uint8_t* Xq = Ssm + SB;
        const uint8_t* Xs = Xq + XQB;
        const uint32_t sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(Ssm + (t == 0 ? rA : rB) * 4) : 0u;
        uint32_t sfb[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) sfb[c] = (t == 0) ? *reinterpret_cast<const uint32_t*>(Xs + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int sub = 0; sub < NSUB; sub++) {
            const int o0 = (((sub * 2) ^ g) << 4) + 4 * t;
            const int o1 = (((sub * 2 + 1) ^ g) << 4) + 4 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + o0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + o0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * KI + o1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * KI + o1);
#pragma unroll
            for (int c = 0; c < CT; c++) {
                const uint8_t* xr = Xq + (c * 8 + g) * XQS + sub * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 1) mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else if (sub == 2) mma_mxf8<2>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                else mma_mxf8<3>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = c * 8 + 2 * t + j;
                float term = 0.f;
                if (m < M) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d])));
                }
                const int base_l = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base_l), t1 = __shfl_sync(0xffffffffu, term, base_l + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base_l + 8), t3 = __shfl_sync(0xffffffffu, term, base_l + 12);
                if (s_ == 0 && m < M) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_upmix_mx8_c1(
        const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) {
    PDL_LAUNCH; tc_csm_upmix_mx8_impl<1>(W, Ws, X, M, normed, mixed);
}
extern "C" __global__ void __launch_bounds__(128, 4) tc_csm_upmix_mx8_c2(
        const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) {
    PDL_LAUNCH; tc_csm_upmix_mx8_impl<2>(W, Ws, X, M, normed, mixed);
}

// ============================================================================================================
// Triple-Buffered Coalesced SMEM-Pipelined Exact W4A16 NVFP4 Tensor Core Small-M GEMM (M = 7..16, 2026-12-12)
// 2 warps (64 threads) = 32 rows/CTA, KI=128, S=3 triple-buffered cp.async + PDL weight-prefetch overlap!
// Accelerates DFlash2 drafting (all FP4 layers + sub-vocab head) & selective-FP4 target layers at M=7..16!
// ============================================================================================================
template <int CT>
__device__ __forceinline__ void tc_csm_fp4_blk(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
        int N, int K, int M, int bx, int z, int ks) {
    constexpr int BR = 32, KI = 128, WRS = 80, S = 3, XQS = 136, TM = 8 * CT;
    constexpr int WB = BR * WRS, SB = BR * 8, XB = TM * XQS * 2, STB = WB + SB + XB;
    __shared__ __align__(16) uint8_t sm[S * STB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * BR, n0 = nb0 + warp * 16;
    const int kc = K / ks, k0 = z * kc, nit = kc / KI;
    const int rA = warp * 16 + g, rB = rA + 8;
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * STB;
        const int kb = k0 + it * KI;
        // 32 rows * 4 chunks of 16B = 128 cp16 -> 2 cp16/thread (64B coalesced!)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = tid + j * 64;
            const int r = i >> 2, ch = i & 3, gr = min(nb0 + r, N - 1);
            cp16(base + r * WRS + ch * 16, W + (size_t)gr * (K >> 1) + (kb >> 1) + ch * 16, true);
        }
        if (tid < BR) {
            const int gr = min(nb0 + tid, N - 1);
            cp8(base + WB + tid * 8, Ws + (size_t)gr * (K >> 4) + (kb >> 4));
        }
    };
    auto stage_x = [&](int it, int b) {
        bf16* xsm = reinterpret_cast<bf16*>(sm + b * STB + WB + SB);
        const int kb = k0 + it * KI;
#pragma unroll
        for (int j = 0; j < 2 * CT; j++) {
            const int i = tid + j * 64;
            const int tok = i >> 4, ch = i & 15;
            cp16(xsm + tok * XQS + ch * 8, X + (size_t)(tok < M ? tok : 0) * ldx + kb + ch * 8, tok < M);
        }
    };
    if (0 < nit) stage_w(0, 0);
    if (1 < nit) stage_w(1, 1);
    PDL_WAIT;
    if (0 < nit) stage_x(0, 0);
    cp_commit();
    if (1 < nit) stage_x(1, 1);
    cp_commit();
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<S - 2>();
        __syncthreads();
        if (it + S - 1 < nit) { stage_w(it + S - 1, (it + S - 1) % S); stage_x(it + S - 1, (it + S - 1) % S); }
        cp_commit();
        const uint8_t* base = sm + (it % S) * STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + WB;
        const bf16* Xsm = reinterpret_cast<const bf16*>(Ssm + SB);
        WRaw<1, 32> wr;
        wr.load_sm(Wsm, Ssm, WRS, 8, rA, rB, t);
        WFrag<1, 32> wf;
        wf.decode(wr);
#pragma unroll
        for (int c = 0; c < CT; c++) {
            uint32_t xb[16];
            const bf16* xr = Xsm + (c * 8 + g) * XQS + 32 * t;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t a = (uint32_t)__cvta_generic_to_shared(xr + 8 * i);
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb[4 * i]), "=r"(xb[4 * i + 1]), "=r"(xb[4 * i + 2]), "=r"(xb[4 * i + 3]) : "r"(a));
            }
#pragma unroll
            for (int s = 0; s < 8; s++) mma16816(acc[c], wf.a[s][0], wf.a[s][1], wf.a[s][2], wf.a[s][3], xb[2 * s], xb[2 * s + 1]);
        }
    }
    cp_wait<0>();
    if (n0 >= N) return;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(64, 6) tc_csm_fp4_c1(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_fp4_blk<1>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
extern "C" __global__ void __launch_bounds__(64, 5) tc_csm_fp4_c2(
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) {
    PDL_LAUNCH; tc_csm_fp4_blk<2>(W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, gridDim.y);
}
template <int CT>
__device__ __forceinline__ void tc_csm_fp4_multi_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 31) / 32;
    tc_csm_fp4_blk<CT>(mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, local / nb, mm.ks);
}
extern "C" __global__ void __launch_bounds__(64, 6) tc_csm_fp4_multi_c1(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_fp4_multi_impl<1>(a, X, ldx, K, M);
}
extern "C" __global__ void __launch_bounds__(64, 5) tc_csm_fp4_multi_c2(const MultiArgs a, const bf16* X, int ldx, int K, int M) {
    PDL_LAUNCH; tc_csm_fp4_multi_impl<2>(a, X, ldx, K, M);
}

// ============================================================================================================
// 128B-Coalesced SMEM-Staged BF16-MMA Small-M GEMMs (M = 1..31, 2026-12-13):
// - Zero X re-quantization (keeps exact BF16 activations & exact mma.m16n8k16 precision!)
// - Double-buffered cp.async.cg loads 64 rows x 128B/row (8 contiguous threads/row = full 128B LPDDR5X burst!)
// - Bit-identical K-summation order to warp_tile<FMT, 32> across CT=1, 2, 4 -> 100% test-rowseq row-invariant!
// - Only 16.5-18 KiB SMEM -> 5 CTAs/SM occupancy, PDL weight-prefetch overlap!
// ============================================================================================================
template <int FMT, int CT, int XB = 0>
__device__ __forceinline__ void tc_coal_dense_blk(
        uint8_t* sm, const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, float ws2,
        const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
        int N, int K, int M, int bx, int by, int z, int ks) {
    constexpr int BK = (FMT == 4) ? 512 : ((FMT == 1) ? 256 : ((FMT == 3) ? 128 : 64));
    constexpr int WB = 64 * 128; // 8 KiB
    constexpr int SB = (FMT == 1 || FMT == 4) ? (64 * 16) : ((FMT == 3) ? (64 * 4) : 0);
    constexpr int STB = WB + SB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = bx * 64, n0 = nb0 + warp * 16, m0 = by * 8 * CT;
    const int rA = warp * 16 + g, rB = rA + 8;
    const int kc = K / ks, k0 = z * kc, nit = kc / BK;
    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { const int m = m0 + c * 8 + g; xc[c] = m < M ? X + (size_t)m * ldx : nullptr; }
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * STB;
        const int kb = k0 + it * BK;
        const size_t rbytes = (FMT == 4) ? (size_t)(K >> 2) : ((FMT == 1) ? (size_t)(K >> 1) : ((FMT == 3) ? (size_t)K : (size_t)K * 2));
        const size_t kb_bytes = (FMT == 4) ? (size_t)(kb >> 2) : ((FMT == 1) ? (size_t)(kb >> 1) : ((FMT == 3) ? (size_t)kb : (size_t)kb * 2));
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * 128;
            const int r = i >> 3, ch = i & 7, gr = min(nb0 + r, N - 1);
            cp16(base + r * 128 + ((ch ^ (r & 7)) << 4), W + (size_t)gr * rbytes + kb_bytes + ch * 16, true);
        }
        if constexpr (FMT == 3) {
            if (tid < 64) {
                const int gr = min(nb0 + tid, N - 1);
                cp4(base + WB + tid * 4, Ws + (size_t)gr * (K >> 5) + (kb >> 5));
            }
        } else if constexpr (FMT == 1) {
            if (tid < 64) {
                const int gr = min(nb0 + tid, N - 1);
                cp16(base + WB + tid * 16, Ws + (size_t)gr * (K >> 4) + (kb >> 4), true);
            }
        } else if constexpr (FMT == 4) {
            if (tid < 64) {
                const int gr = min(nb0 + tid, N - 1);
                cp16(base + WB + tid * 16, Ws + (size_t)gr * (K >> 5) + (kb >> 5), true);
            }
        }
        cp_commit();
    };
    if (nit > 0) stage_w(0, 0);
    if ((g_pf & 1) && nit > 1 && tid < 64) {
        const size_t rbytes = (FMT == 4) ? (size_t)(K >> 2) : ((FMT == 1) ? (size_t)(K >> 1) : ((FMT == 3) ? (size_t)K : (size_t)K * 2));
        const size_t kb1 = (FMT == 4) ? (size_t)((k0 + BK) >> 2) : ((FMT == 1) ? (size_t)((k0 + BK) >> 1) : ((FMT == 3) ? (size_t)(k0 + BK) : (size_t)(k0 + BK) * 2));
        const int gr = min(nb0 + tid, N - 1);
        pf_l2(W + (size_t)gr * rbytes + kb1, (uint32_t)(nit - 1) * 128u);
        if constexpr (FMT == 3) pf_l2_line(Ws + (size_t)gr * (K >> 5) + (k0 >> 5));
        else if constexpr (FMT == 1) pf_l2_line(Ws + (size_t)gr * (K >> 4) + (k0 >> 4));
        else if constexpr (FMT == 4) pf_l2_line(Ws + (size_t)gr * (K >> 5) + (k0 >> 5));
    }
    PDL_WAIT;
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < nit) stage_w(it + 1, (it + 1) & 1);
        const uint8_t* base = sm + (it & 1) * STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + WB;
        const int kb = k0 + it * BK;
        if constexpr (FMT == 3) {
#pragma unroll
            for (int hb = 0; hb < 2; hb++) {
                const uint4 wa = *reinterpret_cast<const uint4*>(Wsm + rA * 128 + (((4 * hb + t) ^ g) << 4));
                const uint4 wb = *reinterpret_cast<const uint4*>(Wsm + rB * 128 + (((4 * hb + t) ^ g) << 4));
                const float sA = __uint_as_float((uint32_t)Ssm[rA * 4 + 2 * hb + (t >> 1)] << 23);
                const float sB = __uint_as_float((uint32_t)Ssm[rB * 4 + 2 * hb + (t >> 1)] << 23);
                const uint32_t ca[4] = { wa.x, wa.y, wa.z, wa.w };
                const uint32_t cb[4] = { wb.x, wb.y, wb.z, wb.w };
                uint32_t a[4][4];
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    a[s][0] = e4m3x2bf(ca[s] & 0xffffu, sA); a[s][1] = e4m3x2bf(cb[s] & 0xffffu, sB);
                    a[s][2] = e4m3x2bf(ca[s] >> 16, sA);     a[s][3] = e4m3x2bf(cb[s] >> 16, sB);
                }
                const int kb_h = kb + 64 * hb + 16 * t;
                if constexpr (XB != 0) { // opt-dec2 FERRITE_COAL_XB: every token tile's X loads issued before the mma chain
                    uint4 xA[CT], xB[CT];
#pragma unroll
                    for (int c = 0; c < CT; c++) {
                        xA[c] = make_uint4(0u, 0u, 0u, 0u); xB[c] = xA[c];
                        if (xc[c]) {
                            const bf16* pp = xc[c] + kb_h;
                            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xA[c].x), "=r"(xA[c].y), "=r"(xA[c].z), "=r"(xA[c].w) : "l"(pp));
                            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xB[c].x), "=r"(xB[c].y), "=r"(xB[c].z), "=r"(xB[c].w) : "l"(pp + 8));
                        }
                    }
#pragma unroll
                    for (int c = 0; c < CT; c++) {
                        if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                        mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], xA[c].x, xA[c].y);
                        mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], xA[c].z, xA[c].w);
                        mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], xB[c].x, xB[c].y);
                        mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], xB[c].z, xB[c].w);
                    }
                } else {
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
                    if (xc[c]) {
                        const bf16* pp = xc[c] + kb_h;
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "l"(pp));
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1.x), "=r"(x1.y), "=r"(x1.z), "=r"(x1.w) : "l"(pp + 8));
                    }
                    mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                    mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                    mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                    mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
                }
                }
            }
        } else if constexpr (FMT == 1) {
#pragma unroll
            for (int hb = 0; hb < 2; hb++) {
                const uint4 wa = *reinterpret_cast<const uint4*>(Wsm + rA * 128 + (((4 * hb + t) ^ g) << 4));
                const uint4 wb = *reinterpret_cast<const uint4*>(Wsm + rB * 128 + (((4 * hb + t) ^ g) << 4));
                const uint32_t sa2 = *reinterpret_cast<const unsigned short*>(Ssm + rA * 16 + 8 * hb + 2 * t);
                const uint32_t sb2 = *reinterpret_cast<const unsigned short*>(Ssm + rB * 16 + 8 * hb + 2 * t);
                const int kb_h = kb + 128 * hb + 32 * t;
#pragma unroll
                for (int grp = 0; grp < 2; grp++) {
                    const uint32_t sA = bf2(e4m3v(sa2 >> (8 * grp))), sB = bf2(e4m3v(sb2 >> (8 * grp)));
                    const uint32_t w0 = (grp == 0) ? wa.x : wa.z, w1 = (grp == 0) ? wa.y : wa.w;
                    const uint32_t v0 = (grp == 0) ? wb.x : wb.z, v1 = (grp == 0) ? wb.y : wb.w;
                    uint32_t a[4][4];
                    a[0][0] = hmul2u(fp4x2(w0), sA);       a[0][1] = hmul2u(fp4x2(v0), sB);
                    a[0][2] = hmul2u(fp4x2(w0 >> 8), sA);  a[0][3] = hmul2u(fp4x2(v0 >> 8), sB);
                    a[1][0] = hmul2u(fp4x2(w0 >> 16), sA); a[1][1] = hmul2u(fp4x2(v0 >> 16), sB);
                    a[1][2] = hmul2u(fp4x2(w0 >> 24), sA); a[1][3] = hmul2u(fp4x2(v0 >> 24), sB);
                    a[2][0] = hmul2u(fp4x2(w1), sA);       a[2][1] = hmul2u(fp4x2(v1), sB);
                    a[2][2] = hmul2u(fp4x2(w1 >> 8), sA);  a[2][3] = hmul2u(fp4x2(v1 >> 8), sB);
                    a[3][0] = hmul2u(fp4x2(w1 >> 16), sA); a[3][1] = hmul2u(fp4x2(v1 >> 16), sB);
                    a[3][2] = hmul2u(fp4x2(w1 >> 24), sA); a[3][3] = hmul2u(fp4x2(v1 >> 24), sB);
                    if constexpr (XB != 0) { // opt-dec2 FERRITE_COAL_XB: every token tile's X loads issued before the mma chain
                        uint4 xA[CT], xB[CT];
#pragma unroll
                        for (int c = 0; c < CT; c++) {
                            xA[c] = make_uint4(0u, 0u, 0u, 0u); xB[c] = xA[c];
                            if (xc[c]) {
                                const bf16* pp = xc[c] + kb_h + 16 * grp;
                                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xA[c].x), "=r"(xA[c].y), "=r"(xA[c].z), "=r"(xA[c].w) : "l"(pp));
                                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xB[c].x), "=r"(xB[c].y), "=r"(xB[c].z), "=r"(xB[c].w) : "l"(pp + 8));
                            }
                        }
#pragma unroll
                        for (int c = 0; c < CT; c++) {
                            if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                            mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], xA[c].x, xA[c].y);
                            mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], xA[c].z, xA[c].w);
                            mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], xB[c].x, xB[c].y);
                            mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], xB[c].z, xB[c].w);
                        }
                    } else {
#pragma unroll
                    for (int c = 0; c < CT; c++) {
                        if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
                        if (xc[c]) {
                            const bf16* pp = xc[c] + kb_h + 16 * grp;
                            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "l"(pp));
                            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1.x), "=r"(x1.y), "=r"(x1.z), "=r"(x1.w) : "l"(pp + 8));
                        }
                        mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                        mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                        mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                        mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
                    }
                    }
                }
            }
        } else if constexpr (FMT == 4) {
#pragma unroll
            for (int hb = 0; hb < 2; hb++) {
                const uint4 wa = *reinterpret_cast<const uint4*>(Wsm + rA * 128 + (((4 * hb + t) ^ g) << 4));
                const uint4 wb = *reinterpret_cast<const uint4*>(Wsm + rB * 128 + (((4 * hb + t) ^ g) << 4));
                const uint32_t sa2 = *reinterpret_cast<const unsigned short*>(Ssm + rA * 16 + 8 * hb + 2 * t);
                const uint32_t sb2 = *reinterpret_cast<const unsigned short*>(Ssm + rB * 16 + 8 * hb + 2 * t);
                const int kb_h = kb + 256 * hb + 64 * t;
#pragma unroll
                for (int grp = 0; grp < 2; grp++) {
                    const float sfA = e4m3v(sa2 >> (8 * grp)), sfB = e4m3v(sb2 >> (8 * grp));
                    const uint32_t loA = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sfA));
                    const uint32_t hiA = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sfA * 3.0f));
                    const uint32_t loB = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sfB));
                    const uint32_t hiB = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(sfB * 3.0f));
                    const uint32_t w0 = (grp == 0) ? wa.x : wa.z, w1 = (grp == 0) ? wa.y : wa.w;
                    const uint32_t v0 = (grp == 0) ? wb.x : wb.z, v1 = (grp == 0) ? wb.y : wb.w;
#pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        const uint32_t ww = (sub == 0) ? w0 : w1, vv = (sub == 0) ? v0 : v1;
                        uint32_t a[4][4];
                        a[0][0] = dual2x2_ps(ww,       loA, hiA); a[0][1] = dual2x2_ps(vv,       loB, hiB);
                        a[0][2] = dual2x2_ps(ww >> 4,  loA, hiA); a[0][3] = dual2x2_ps(vv >> 4,  loB, hiB);
                        a[1][0] = dual2x2_ps(ww >> 8,  loA, hiA); a[1][1] = dual2x2_ps(vv >> 8,  loB, hiB);
                        a[1][2] = dual2x2_ps(ww >> 12, loA, hiA); a[1][3] = dual2x2_ps(vv >> 12, loB, hiB);
                        a[2][0] = dual2x2_ps(ww >> 16, loA, hiA); a[2][1] = dual2x2_ps(vv >> 16, loB, hiB);
                        a[2][2] = dual2x2_ps(ww >> 20, loA, hiA); a[2][3] = dual2x2_ps(vv >> 20, loB, hiB);
                        a[3][0] = dual2x2_ps(ww >> 24, loA, hiA); a[3][1] = dual2x2_ps(vv >> 24, loB, hiB);
                        a[3][2] = dual2x2_ps(ww >> 28, loA, hiA); a[3][3] = dual2x2_ps(vv >> 28, loB, hiB);
                        if constexpr (XB != 0) { // opt-dec2 FERRITE_COAL_XB: every token tile's X loads issued before the mma chain
                            uint4 xA[CT], xB[CT];
#pragma unroll
                            for (int c = 0; c < CT; c++) {
                                xA[c] = make_uint4(0u, 0u, 0u, 0u); xB[c] = xA[c];
                                if (xc[c]) {
                                    const bf16* pp = xc[c] + kb_h + 32 * grp + 16 * sub;
                                    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xA[c].x), "=r"(xA[c].y), "=r"(xA[c].z), "=r"(xA[c].w) : "l"(pp));
                                    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xB[c].x), "=r"(xB[c].y), "=r"(xB[c].z), "=r"(xB[c].w) : "l"(pp + 8));
                                }
                            }
#pragma unroll
                            for (int c = 0; c < CT; c++) {
                                if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                                mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], xA[c].x, xA[c].y);
                                mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], xA[c].z, xA[c].w);
                                mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], xB[c].x, xB[c].y);
                                mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], xB[c].z, xB[c].w);
                            }
                        } else {
#pragma unroll
                        for (int c = 0; c < CT; c++) {
                            if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
                            if (xc[c]) {
                                const bf16* pp = xc[c] + kb_h + 32 * grp + 16 * sub;
                                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "l"(pp));
                                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1.x), "=r"(x1.y), "=r"(x1.z), "=r"(x1.w) : "l"(pp + 8));
                            }
                            mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                            mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                            mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                            mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
                        }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int hb = 0; hb < 2; hb++) {
                const uint4 wa = *reinterpret_cast<const uint4*>(Wsm + rA * 128 + (((4 * hb + t) ^ g) << 4));
                const uint4 wb = *reinterpret_cast<const uint4*>(Wsm + rB * 128 + (((4 * hb + t) ^ g) << 4));
                const int kb_h = kb + 32 * hb + 8 * t;
#pragma unroll
                if constexpr (XB != 0) {
                    uint4 xA[CT];
#pragma unroll
                    for (int c = 0; c < CT; c++) {
                        xA[c] = make_uint4(0u, 0u, 0u, 0u);
                        if (xc[c]) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xA[c].x), "=r"(xA[c].y), "=r"(xA[c].z), "=r"(xA[c].w) : "l"(xc[c] + kb_h));
                    }
#pragma unroll
                    for (int c = 0; c < CT; c++) {
                        if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                        mma16816(acc[c], wa.x, wb.x, wa.y, wb.y, xA[c].x, xA[c].y);
                        mma16816(acc[c], wa.z, wb.z, wa.w, wb.w, xA[c].z, xA[c].w);
                    }
                } else
                for (int c = 0; c < CT; c++) {
                    if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                    uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
                    if (xc[c]) {
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "l"(xc[c] + kb_h));
                    }
                    mma16816(acc[c], wa.x, wb.x, wa.y, wb.y, x0.x, x0.y);
                    mma16816(acc[c], wa.z, wb.z, wa.w, wb.w, x0.z, x0.w);
                }
            }
        }
    }
    if (n0 >= N) return;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                if (n < N && m < M) {
                    if (ks == 1) {
                        const float v = acc[c][2 * h + j] * ws2;
                        if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)m * (-ldy) + n] = __float2bfloat16_rn(v);
                        else Y[(size_t)m * ldy + n] = v;
                    } else Y[((size_t)z * M + m) * N + n] = acc[c][2 * h + j];
                }
            }
        }
    }
}

#define TCCD(FMT, CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_dense_f##FMT##_c##CT( \
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { \
    PDL_LAUNCH; \
    constexpr int SB_ = (FMT == 1 || FMT == 4) ? (64 * 16) : ((FMT == 3) ? (64 * 4) : 0); \
    __shared__ __align__(16) uint8_t sm[2 * (64 * 128 + SB_)]; \
    tc_coal_dense_blk<FMT, CT>(sm, W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z); }
TCCD(0, 1, 5) TCCD(0, 2, 5) TCCD(0, 4, 4)
TCCD(1, 1, 5) TCCD(1, 2, 5) TCCD(1, 4, 4)
TCCD(3, 1, 5) TCCD(3, 2, 5) TCCD(3, 4, 4)
TCCD(4, 1, 5) TCCD(4, 2, 5) TCCD(4, 4, 4)
// opt-dec2 FERRITE_COAL_XB=1: same kernels with the token tiles' X loads batched ahead of the mma chain (bit-identical)
#define TCCDX(FMT, CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_dense_xb_f##FMT##_c##CT( \
        const uint8_t* W, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { \
    PDL_LAUNCH; \
    constexpr int SB_ = (FMT == 1 || FMT == 4) ? (64 * 16) : ((FMT == 3) ? (64 * 4) : 0); \
    __shared__ __align__(16) uint8_t sm[2 * (64 * 128 + SB_)]; \
    tc_coal_dense_blk<FMT, CT, 1>(sm, W, Ws, ws2, X, ldx, Y, ldy, N, K, M, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z); }
TCCDX(0, 2, 5) TCCDX(0, 4, 4) TCCDX(1, 2, 5) TCCDX(1, 4, 4) TCCDX(3, 2, 5) TCCDX(3, 4, 4) TCCDX(4, 2, 5) TCCDX(4, 4, 4)

template <int CT, int XB = 0>
__device__ __forceinline__ void tc_coal_multi_mix_impl(const MultiArgs& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    __shared__ __align__(16) uint8_t sm[2 * (64 * 128 + 64 * 16)];
    int i = 0;
    while (i + 1 < a.nmat && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const MultiMat& mm = a.m[i];
    const int local = blockIdx.x - mm.b0, nb = (mm.n + 63) / 64;
    if (mm.fmt == 0) tc_coal_dense_blk<0, CT, XB>(sm, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
    else if (mm.fmt == 1) tc_coal_dense_blk<1, CT, XB>(sm, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
    else tc_coal_dense_blk<3, CT, XB>(sm, mm.w, mm.s, mm.ws2, X, ldx, mm.y, mm.ldy, mm.n, K, M, local % nb, blockIdx.y, local / nb, mm.ks);
}
#define TCCM(CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_multi_mix_c##CT(const MultiArgs a, const bf16* X, int ldx, int K, int M) { \
    PDL_LAUNCH; tc_coal_multi_mix_impl<CT>(a, X, ldx, K, M); }
TCCM(1, 5) TCCM(2, 5) TCCM(4, 4)
#define TCCMX(CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_multi_mix_xb_c##CT(const MultiArgs a, const bf16* X, int ldx, int K, int M) { \
    PDL_LAUNCH; tc_coal_multi_mix_impl<CT, 1>(a, X, ldx, K, M); }
TCCMX(2, 5) TCCMX(4, 4)

// 128B-Coalesced SMEM-Staged BF16-MMA fused HC upmix (N=8192, K=256 MXFP8, bit-identical to tc_upmix_f3_c{1,2,4})!
template <int CT, int XB = 0>
__device__ __forceinline__ void tc_coal_upmix_f3_impl(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X, int M,
        const bf16* __restrict__ normed, bf16* __restrict__ mixed) {
    constexpr int WB = 64 * 128, SB = 64 * 4, STB = WB + SB;
    __shared__ __align__(16) uint8_t sm[2 * STB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb0 = blockIdx.x * 64, n0 = nb0 + warp * 16, m0 = blockIdx.y * 8 * CT;
    const int rA = warp * 16 + g, rB = rA + 8;
    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { const int m = m0 + c * 8 + g; xc[c] = m < M ? X + (size_t)m * Q4_HCR : nullptr; }
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage_w = [&](int it, int b) {
        uint8_t* base = sm + b * STB;
        const int kb = it * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * 128;
            const int r = i >> 3, ch = i & 7, gr = nb0 + r;
            cp16(base + r * 128 + ((ch ^ (r & 7)) << 4), W + (size_t)gr * Q4_HCR + kb + ch * 16, true);
        }
        if (tid < 64) cp4(base + WB + tid * 4, Ws + (size_t)(nb0 + tid) * (Q4_HCR >> 5) + (kb >> 5));
        cp_commit();
    };
    stage_w(0, 0);
    PDL_WAIT;
#pragma unroll
    for (int it = 0; it < 2; it++) {
        cp_wait<0>();
        __syncthreads();
        if (it == 0) stage_w(1, 1);
        const uint8_t* base = sm + it * STB;
        const uint8_t* Wsm = base;
        const uint8_t* Ssm = base + WB;
        const int kb = it * 128;
#pragma unroll
        for (int hb = 0; hb < 2; hb++) {
            const uint4 wa = *reinterpret_cast<const uint4*>(Wsm + rA * 128 + (((4 * hb + t) ^ g) << 4));
            const uint4 wb = *reinterpret_cast<const uint4*>(Wsm + rB * 128 + (((4 * hb + t) ^ g) << 4));
            const float sA = __uint_as_float((uint32_t)Ssm[rA * 4 + 2 * hb + (t >> 1)] << 23);
            const float sB = __uint_as_float((uint32_t)Ssm[rB * 4 + 2 * hb + (t >> 1)] << 23);
            const uint32_t ca[4] = { wa.x, wa.y, wa.z, wa.w };
            const uint32_t cb[4] = { wb.x, wb.y, wb.z, wb.w };
            uint32_t a[4][4];
#pragma unroll
            for (int s = 0; s < 4; s++) {
                a[s][0] = e4m3x2bf(ca[s] & 0xffffu, sA); a[s][1] = e4m3x2bf(cb[s] & 0xffffu, sB);
                a[s][2] = e4m3x2bf(ca[s] >> 16, sA);     a[s][3] = e4m3x2bf(cb[s] >> 16, sB);
            }
            const int kb_h = kb + 64 * hb + 16 * t;
            if constexpr (XB != 0) { // opt-dec2 FERRITE_COAL_XB: every token tile's X loads issued before the mma chain
                uint4 xA[CT], xB[CT];
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    xA[c] = make_uint4(0u, 0u, 0u, 0u); xB[c] = xA[c];
                    if (xc[c]) {
                        const bf16* pp = xc[c] + kb_h;
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xA[c].x), "=r"(xA[c].y), "=r"(xA[c].z), "=r"(xA[c].w) : "l"(pp));
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xB[c].x), "=r"(xB[c].y), "=r"(xB[c].z), "=r"(xB[c].w) : "l"(pp + 8));
                    }
                }
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                    mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], xA[c].x, xA[c].y);
                    mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], xA[c].z, xA[c].w);
                    mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], xB[c].x, xB[c].y);
                    mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], xB[c].z, xB[c].w);
                }
            } else {
#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (CT > 1 && !__any_sync(0xffffffffu, xc[c] != nullptr)) continue;
                uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
                if (xc[c]) {
                    const bf16* pp = xc[c] + kb_h;
                    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "l"(pp));
                    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1.x), "=r"(x1.y), "=r"(x1.z), "=r"(x1.w) : "l"(pp + 8));
                }
                mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
            }
            }
        }
    }
    const int s_ = g & 3, q = g >> 2;
#pragma unroll
    for (int c = 0; c < CT; c++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int d = (n0 >> 2) + q + 2 * h;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int m = m0 + c * 8 + 2 * t + j;
                float term = 0.f;
                if (m < M) {
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                    const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    term = __bfloat162float(__float2bfloat16_rn(sg * __bfloat162float(normed[(size_t)m * Q4_SD + s_ * Q4_D + d])));
                }
                const int base = (lane & ~12);
                const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                if (s_ == 0 && m < M) {
                    float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                    mixed[(size_t)m * Q4_D + d] = __float2bfloat16_rn(a / 4.0f);
                }
            }
        }
    }
}
#define TCCU(CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_upmix_f3_c##CT( \
        const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) { \
    PDL_LAUNCH; tc_coal_upmix_f3_impl<CT>(W, Ws, X, M, normed, mixed); }
TCCU(1, 5) TCCU(2, 5) TCCU(4, 4)
#define TCCUX(CT, OCC) extern "C" __global__ void __launch_bounds__(128, OCC) tc_coal_upmix_xb_f3_c##CT( \
        const uint8_t* W, const uint8_t* Ws, const bf16* X, int M, const bf16* normed, bf16* mixed) { \
    PDL_LAUNCH; tc_coal_upmix_f3_impl<CT, 1>(W, Ws, X, M, normed, mixed); }
TCCUX(2, 5) TCCUX(4, 4)

// ============================================================================================================
// Native H32-SF4D (2.375 bpw SF4D-32 & 2.625 bpw SF4D-64) Warp-Register LUT Fused MoE Decode & Tensor-Core Prefill
// Canonical universal Gaussian Q2.6 uint8 4D magnitude codebooks (bit-identical to quantization/quantize_h32_sf4d.py in the sdworld/Qwen4-35B-A3B-H32-SF4D64 Hugging Face repo)
// ============================================================================================================
__constant__ uint32_t SF4D_CB32[32] = {
    0x13131313u, 0x16173c16u, 0x1616163cu, 0x3c161817u, 0x173d1616u, 0x141c4648u, 0x471b1449u, 0x1b481a48u,
    0x461b4d15u, 0x1b4b461au, 0x4b471b1au, 0x181c6d1au, 0x6d181c1au, 0x1c6f181au, 0x19191971u, 0x441c4444u,
    0x205c5657u, 0x5b572158u, 0x5a595921u, 0x1e218254u, 0x841d2256u, 0x7e1e6120u, 0x1f205289u, 0x23871e56u,
    0x1f608121u, 0x511f208cu, 0x63811f20u, 0x2052208du, 0x3b219b1eu, 0x229a401fu, 0x9c3b221fu, 0x632d6c65u
};
__constant__ uint32_t SF4D_CB64[64] = {
    0x1115100fu, 0x12101331u, 0x0f103612u, 0x3c0f1113u, 0x2a311115u, 0x12352b15u, 0x2f143613u, 0x12331339u,
    0x104d1013u, 0x3613163cu, 0x13143a3bu, 0x4e311614u, 0x14315016u, 0x1513145du, 0x53143715u, 0x13116416u,
    0x3833333eu, 0x3f44103du, 0x3b5c1614u, 0x3b114d39u, 0x3c434412u, 0x175f163du, 0x1246433fu, 0x6116133cu,
    0x15603d16u, 0x71151613u, 0x15401866u, 0x14174167u, 0x3e196914u, 0x46181367u, 0x17196b47u, 0x18801718u,
    0x6e4d1418u, 0x184c711au, 0x42194069u, 0x6b194043u, 0x6b43411au, 0x3e663a3au, 0x71165a17u, 0x403e673cu,
    0x434d1a6du, 0x71471a4du, 0x1c48516eu, 0x1b1b1b96u, 0x1b1b9a1cu, 0x1983205du, 0x58872019u, 0x1f8a5a1au,
    0xa21f1e20u, 0x5b197461u, 0x5f6c6a1cu, 0x8f1d2167u, 0x1f786857u, 0x5d249721u, 0x22206099u, 0x59861e5au,
    0x20299861u, 0x2160249bu, 0x5d24249du, 0x66555669u, 0x24b32428u, 0x26619f23u, 0x996a2726u, 0x9e2b642cu
};

__device__ __forceinline__ float sf4d_e4m3_f32(uint32_t b) {
    return __uint_as_float(e4m3_pos_bf(b & 0x7fu) << 16);
}
__device__ __forceinline__ float sf4d_warp_load_sc(const uint8_t* __restrict__ ws_row, int kb, int lane) {
    uint32_t sb = (lane < 8) ? (uint32_t)ws_row[(kb >> 6) + lane] : 0u;
    uint32_t sl = __shfl_sync(0xffffffffu, sb, lane >> 2);
    return sf4d_e4m3_f32(sl);
}
template <int BITS>
__device__ __forceinline__ void sf4d_load_stripe(const uint8_t* __restrict__ w_row, int stripe, int lane, uint32_t& w_lo, uint32_t& w_hi) {
    constexpr int SB = (BITS == 6) ? 160 : 144;
    const uint8_t* p = w_row + (size_t)stripe * SB;
    w_lo = lds4(p + 4 * lane);
    if constexpr (BITS == 6) {
        w_hi = lds1(p + 128 + lane);
    } else {
        uint32_t hb = lds1(p + 128 + (lane >> 1));
        w_hi = (lane & 1) ? (hb >> 4) : (hb & 0xfu);
    }
}
template <int BITS>
__device__ __forceinline__ void sf4d_unpack4(uint32_t w_lo, uint32_t w_hi, int q, float sc, uint32_t lut0, uint32_t lut1,
        float& w0, float& w1, float& w2, float& w3) {
    const uint32_t sgn4 = (w_lo >> (4 * q)) & 0xfu;
    const uint32_t lo4 = (w_lo >> (16 + 4 * q)) & 0xfu;
    uint32_t m;
    if constexpr (BITS == 6) {
        const uint32_t idx = lo4 | (((w_hi >> (2 * q)) & 3u) << 4);
        const uint32_t m0 = __shfl_sync(0xffffffffu, lut0, idx & 31u);
        const uint32_t m1 = __shfl_sync(0xffffffffu, lut1, idx & 31u);
        m = (idx & 32u) ? m1 : m0;
    } else {
        const uint32_t idx = lo4 | (((w_hi >> q) & 1u) << 4);
        m = __shfl_sync(0xffffffffu, lut0, idx);
    }
    w0 = __int_as_float(__float_as_int((float)(m & 0xffu) * sc) ^ ((sgn4 & 1u) << 31));
    w1 = __int_as_float(__float_as_int((float)((m >> 8) & 0xffu) * sc) ^ ((sgn4 & 2u) << 30));
    w2 = __int_as_float(__float_as_int((float)((m >> 16) & 0xffu) * sc) ^ ((sgn4 & 4u) << 29));
    w3 = __int_as_float(__float_as_int((float)(m >> 24) * sc) ^ ((sgn4 & 8u) << 28));
}

// Fused Warp-Register SF4D MoE Gate+Up+SwiGLU for small M (M <= 16): reads 152B (SF4D32) or 168B (SF4D64) per 512 weights!
template <int BITS, int C_MAX>
__device__ __forceinline__ void tc_warp_moe_sf4d_gu_sw_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, bf16* __restrict__ eact) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint4 sX[C_MAX][64];
    __shared__ int s_rows[C_MAX], s_ks[C_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t lut0 = (BITS == 6) ? SF4D_CB64[lane] : SF4D_CB32[lane];
    const uint32_t lut1 = (BITS == 6) ? SF4D_CB64[lane + 32] : 0u;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int r = blockIdx.x * 8 + warp;
    const ExpPtr* E = ep + e;
    constexpr size_t ROW_B = (BITS == 6) ? (Q4_D * 5 / 16) : (Q4_D * 9 / 32);
    const uint8_t* wg_row = E->gc + (size_t)r * ROW_B;
    const uint8_t* wgs_row = E->gs + (size_t)r * (Q4_D >> 6);
    const uint8_t* wu_row = E->uc + (size_t)r * ROW_B;
    const uint8_t* wus_row = E->us + (size_t)r * (Q4_D >> 6);
    const float sc_g = E->wg, sc_u = E->wu;
    const int sx_idx0 = warp_swz(2 * lane), sx_idx1 = warp_swz(2 * lane + 1);
    for (int c0 = 0; c0 < cnt; c0 += C_MAX) {
        const int nc = min(C_MAX, cnt - c0);
        if (tid < C_MAX) {
            if (tid < nc) { const int p = prs[start + c0 + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
            else { s_rows[tid] = 0; s_ks[tid] = 0; }
        }
        __syncthreads();
        float ag[C_MAX], au[C_MAX];
#pragma unroll
        for (int c = 0; c < C_MAX; c++) { ag[c] = 0.f; au[c] = 0.f; }
        uint32_t cg_lo, cg_hi, cu_lo, cu_hi;
        sf4d_load_stripe<BITS>(wg_row, 0, lane, cg_lo, cg_hi);
        sf4d_load_stripe<BITS>(wu_row, 0, lane, cu_lo, cu_hi);
        float csg = sf4d_warp_load_sc(wgs_row, 0, lane), csu = sf4d_warp_load_sc(wus_row, 0, lane);
        const int tot_u4 = nc * 64;
#pragma unroll
        for (int st = 0; st < 4; st++) {
            const int kb = st * 512;
            for (int i = tid; i < tot_u4; i += 256) {
                const int cc = i >> 6, col = i & 63;
                uint4 xv;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)s_rows[cc] * Q4_D + kb + col * 8));
                sX[cc][warp_swz(col)] = xv;
            }
            __syncthreads();
            uint32_t ng_lo = 0u, ng_hi = 0u, nu_lo = 0u, nu_hi = 0u;
            float nsg = 0.f, nsu = 0.f;
            if (st + 1 < 4) {
                sf4d_load_stripe<BITS>(wg_row, st + 1, lane, ng_lo, ng_hi);
                sf4d_load_stripe<BITS>(wu_row, st + 1, lane, nu_lo, nu_hi);
                nsg = sf4d_warp_load_sc(wgs_row, kb + 512, lane);
                nsu = sf4d_warp_load_sc(wus_row, kb + 512, lane);
            }
            const uint32_t* sXp = reinterpret_cast<const uint32_t*>(&sX[0][0]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
                sf4d_unpack4<BITS>(cg_lo, cg_hi, q, csg, lut0, lut1, wg0, wg1, wg2, wg3);
                sf4d_unpack4<BITS>(cu_lo, cu_hi, q, csu, lut0, lut1, wu0, wu1, wu2, wu3);
                const int idx = (q < 2) ? sx_idx0 : sx_idx1;
                const int sub = (q & 1) * 2;
#pragma unroll
                for (int c = 0; c < C_MAX; c++) {
                    if (c < nc) {
                        const uint2 x2 = *reinterpret_cast<const uint2*>(sXp + (c * 64 + idx) * 4 + sub);
                        warp_fma4(ag[c], wg0, wg1, wg2, wg3, x2.x, x2.y);
                        warp_fma4(au[c], wu0, wu1, wu2, wu3, x2.x, x2.y);
                    }
                }
            }
            cg_lo = ng_lo; cg_hi = ng_hi; cu_lo = nu_lo; cu_hi = nu_hi; csg = nsg; csu = nsu;
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < C_MAX; c++) {
            if (c < nc) {
                float vg = ag[c], vu = au[c];
                vg += __shfl_xor_sync(0xffffffffu, vg, 16); vu += __shfl_xor_sync(0xffffffffu, vu, 16);
                vg += __shfl_xor_sync(0xffffffffu, vg, 8);  vu += __shfl_xor_sync(0xffffffffu, vu, 8);
                vg += __shfl_xor_sync(0xffffffffu, vg, 4);  vu += __shfl_xor_sync(0xffffffffu, vu, 4);
                vg += __shfl_xor_sync(0xffffffffu, vg, 2);  vu += __shfl_xor_sync(0xffffffffu, vu, 2);
                vg += __shfl_xor_sync(0xffffffffu, vg, 1);  vu += __shfl_xor_sync(0xffffffffu, vu, 1);
                if (lane == 0) {
                    const float g = warp_bfr(vg * sc_g), u = warp_bfr(vu * sc_u);
                    eact[(size_t)s_rows[c] * Q4_ACT_TOT + s_ks[c] * Q4_MOE_I + r] = __float2bfloat16_rn(warp_bfr(g / (1.0f + __expf(-g))) * u);
                }
            }
        }
        if (c0 + C_MAX < cnt) __syncthreads();
    }
}
#define TCSF_GU(B, C) extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe_sf4d##B##_gu_sw_c##C( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) { \
    PDL_ENTRY tc_warp_moe_sf4d_gu_sw_impl<B, C>(ep, ent, nexp, prs, X, eact); }
TCSF_GU(5, 1) TCSF_GU(5, 8) TCSF_GU(6, 1) TCSF_GU(6, 8)

// 1-Shot Warp-Register SF4D MoE Down Projection with Fused H_32 Transform on sX load (K=512 -> ZERO K-loop, ZERO extra launch!)
template <int BITS, int C_MAX, bool DO_H32>
__device__ __forceinline__ void tc_warp_moe_sf4d_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint4 sX[C_MAX][64];
    __shared__ int s_rows[C_MAX], s_ks[C_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t lut0 = (BITS == 6) ? SF4D_CB64[lane] : SF4D_CB32[lane];
    const uint32_t lut1 = (BITS == 6) ? SF4D_CB64[lane + 32] : 0u;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int r = blockIdx.x * 8 + warp;
    const ExpPtr* E = ep + e;
    constexpr size_t ROW_B = (BITS == 6) ? (Q4_MOE_I * 5 / 16) : (Q4_MOE_I * 9 / 32);
    uint32_t cw_lo, cw_hi;
    sf4d_load_stripe<BITS>(E->dc + (size_t)r * ROW_B, 0, lane, cw_lo, cw_hi);
    const float csc = sf4d_warp_load_sc(E->ds + (size_t)r * (Q4_MOE_I >> 6), 0, lane);
    const float sc_d = E->wd;
    const int sx_idx0 = warp_swz(2 * lane), sx_idx1 = warp_swz(2 * lane + 1);
    const uint32_t* sXp = reinterpret_cast<const uint32_t*>(&sX[0][0]);
    for (int c0 = 0; c0 < cnt; c0 += C_MAX) {
        const int nc = min(C_MAX, cnt - c0);
        if (tid < C_MAX) {
            if (tid < nc) { const int p = prs[start + c0 + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
            else { s_rows[tid] = 0; s_ks[tid] = 0; }
        }
        __syncthreads();
        if constexpr (DO_H32) {
            const int nblk = nc * 16;
            for (int b = warp; b < nblk; b += 8) {
                const int cc = b >> 4, blk32 = b & 15;
                float v = __bfloat162float(X[(size_t)s_rows[cc] * Q4_ACT_TOT + s_ks[cc] * Q4_MOE_I + blk32 * 32 + lane]);
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float o = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (o - v) : (v + o);
                }
                const int col = blk32 * 4 + (lane >> 3);
                reinterpret_cast<bf16*>(&sX[cc][warp_swz(col)])[lane & 7] = __float2bfloat16_rn(v * 0.1767766952966369f);
            }
        } else {
            const int tot_u4 = nc * 64;
            for (int i = tid; i < tot_u4; i += 256) {
                const int cc = i >> 6, col = i & 63;
                uint4 xv;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)s_rows[cc] * Q4_ACT_TOT + s_ks[cc] * Q4_MOE_I + col * 8));
                sX[cc][warp_swz(col)] = xv;
            }
        }
        __syncthreads();
        float acc[C_MAX];
#pragma unroll
        for (int c = 0; c < C_MAX; c++) acc[c] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float w0, w1, w2, w3;
            sf4d_unpack4<BITS>(cw_lo, cw_hi, q, csc, lut0, lut1, w0, w1, w2, w3);
            const int idx = (q < 2) ? sx_idx0 : sx_idx1;
            const int sub = (q & 1) * 2;
#pragma unroll
            for (int c = 0; c < C_MAX; c++) {
                if (c < nc) {
                    const uint2 x2 = *reinterpret_cast<const uint2*>(sXp + (c * 64 + idx) * 4 + sub);
                    warp_fma4(acc[c], w0, w1, w2, w3, x2.x, x2.y);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < C_MAX; c++) {
            if (c < nc) {
                float v = acc[c];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0) {
                    const size_t yb = ((size_t)s_rows[c] * (bfo ? Q4_TOPK : Q4_NSLOTS) + s_ks[c]) * Q4_D + r;
                    ysto(Y, yb, v * sc_d, bfo);
                }
            }
        }
        if (c0 + C_MAX < cnt) __syncthreads();
    }
}
#define TCSF_DN(B, C, H, SUF) extern "C" __global__ void __launch_bounds__(256, 4) tc_warp_moe_sf4d##B##_dn##SUF##_c##C( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_warp_moe_sf4d_dn_impl<B, C, H>(ep, ent, nexp, prs, X, Y, bfo); }
TCSF_DN(5, 1, true, _h32) TCSF_DN(5, 8, true, _h32) TCSF_DN(6, 1, true, _h32) TCSF_DN(6, 8, true, _h32)
TCSF_DN(5, 1, false, )    TCSF_DN(5, 8, false, )    TCSF_DN(6, 1, false, )    TCSF_DN(6, 8, false, )

// Fast Tensor-Core (mma16816) SF4D MoE Down Projection for small/medium M (M <= 31): grid (16, ny, 1) x 256 (128 rows/CTA!)
// Loads entire K=512 eact tile ONCE into 8 KiB SMEM with fused H_32 (16x fewer CTAs & redundant H_32 loads vs warp_moe_dn!), ZERO barriers in K-loop!
template <int BITS, bool DO_H32>
__device__ __forceinline__ void tc_moe_sf4d_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int TOK = 8, BR = 128;
    constexpr int SB = (BITS == 6) ? 160 : 144;
    __shared__ int s_rows[TOK], s_ks[TOK];
    __shared__ __align__(16) bf16 sX[TOK][512]; // 8 x 512 bf16 = 8 KiB SMEM (6 CTAs/SM!)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint32_t lut0 = (BITS == 6) ? SF4D_CB64[lane] : SF4D_CB32[lane];
    const uint32_t lut1 = (BITS == 6) ? SF4D_CB64[lane + 32] : 0u;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int n0 = blockIdx.x * BR + warp * 16;
    const int rA = n0 + g, rB = rA + 8;
    const ExpPtr* E = ep + e;
    const uint8_t* pA = E->dc + (size_t)rA * SB;
    const uint8_t* pB = E->dc + (size_t)rB * SB;
    const uint8_t* sA_p = E->ds + (size_t)rA * 8;
    const uint8_t* sB_p = E->ds + (size_t)rB * 8;
    const float sc_d = E->wd;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        const int nc = min(TOK, cnt - c0);
        if (tid < TOK) {
            if (tid < nc) { const int p = prs[start + c0 + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
            else { s_rows[tid] = -1; s_ks[tid] = 0; }
        }
        __syncthreads();
        if constexpr (DO_H32) {
            const int nblk = nc * 16;
            for (int b = warp; b < nblk; b += 8) {
                const int cc = b >> 4, blk32 = b & 15;
                float v = __bfloat162float(X[(size_t)s_rows[cc] * Q4_ACT_TOT + s_ks[cc] * Q4_MOE_I + blk32 * 32 + lane]);
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    float o = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (o - v) : (v + o);
                }
                sX[cc][blk32 * 32 + lane] = __float2bfloat16_rn(v * 0.1767766952966369f);
            }
        } else {
            const int tot_u4 = nc * 64;
            for (int i = tid; i < tot_u4; i += 256) {
                const int cc = i >> 6, col = i & 63;
                uint4 xv;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv.x), "=r"(xv.y), "=r"(xv.z), "=r"(xv.w) : "l"(X + (size_t)s_rows[cc] * Q4_ACT_TOT + s_ks[cc] * Q4_MOE_I + col * 8));
                *reinterpret_cast<uint4*>(&sX[cc][col * 8]) = xv;
            }
        }
        __syncthreads();
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const bool g_valid = (g < nc);
#pragma unroll
        for (int s64 = 0; s64 < 8; s64++) {
            const int ls = s64 * 4 + t;
            const uint32_t wloA = lds4(pA + 4 * ls), wloB = lds4(pB + 4 * ls);
            uint32_t whiA, whiB;
            if constexpr (BITS == 6) {
                whiA = lds1(pA + 128 + ls); whiB = lds1(pB + 128 + ls);
            } else {
                const uint32_t hA = lds1(pA + 128 + (ls >> 1)), hB = lds1(pB + 128 + (ls >> 1));
                whiA = (ls & 1) ? (hA >> 4) : (hA & 0xfu);
                whiB = (ls & 1) ? (hB >> 4) : (hB & 0xfu);
            }
            const float scA = sf4d_e4m3_f32(lds1(sA_p + s64)), scB = sf4d_e4m3_f32(lds1(sB_p + s64));
            const bf16* xp = g_valid ? &sX[g][s64 * 64 + t * 16] : nullptr;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                sf4d_unpack4<BITS>(wloA, whiA, q, scA, lut0, lut1, a0, a1, a2, a3);
                sf4d_unpack4<BITS>(wloB, whiB, q, scB, lut0, lut1, b0, b1, b2, b3);
                __nv_bfloat162 va0 = __floats2bfloat162_rn(a0, a1), va1 = __floats2bfloat162_rn(a2, a3);
                __nv_bfloat162 vb0 = __floats2bfloat162_rn(b0, b1), vb1 = __floats2bfloat162_rn(b2, b3);
                const uint32_t u00 = *reinterpret_cast<uint32_t*>(&va0), u02 = *reinterpret_cast<uint32_t*>(&va1);
                const uint32_t u01 = *reinterpret_cast<uint32_t*>(&vb0), u03 = *reinterpret_cast<uint32_t*>(&vb1);
                const uint2 x2 = g_valid ? *reinterpret_cast<const uint2*>(xp + q * 4) : make_uint2(0u, 0u);
                mma16816(acc, u00, u01, u02, u03, x2.x, x2.y);
            }
        }
#pragma unroll
        for (int j2 = 0; j2 < 2; j2++) {
            const int jj = 2 * t + j2;
            if (jj < nc) {
                const size_t yb = ((size_t)s_rows[jj] * (bfo ? Q4_TOPK : Q4_NSLOTS) + s_ks[jj]) * Q4_D + n0;
                ysto(Y, yb + g, acc[j2] * sc_d, bfo);
                ysto(Y, yb + g + 8, acc[2 + j2] * sc_d, bfo);
            }
        }
        if (c0 + TOK < cnt) __syncthreads();
    }
}
#define TCSF_TC_DN(B, H, SUF) extern "C" __global__ void __launch_bounds__(256, 4) tc_moe_sf4d##B##_dn##SUF( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_moe_sf4d_dn_impl<B, H>(ep, ent, nexp, prs, X, Y, bfo); }
TCSF_TC_DN(5, true, _h32) TCSF_TC_DN(6, true, _h32) TCSF_TC_DN(5, false, ) TCSF_TC_DN(6, false, )

// Tensor-Core (mma16816) SF4D MoE for M > 16 (prefill & multi-stream): grid (N/128, ny, 1) x 256, TOK=64, S=2 cp.async double-buffered!
template <int BITS, int GU, int PF = 0, int TOKT = 64>
__device__ __forceinline__ void tc_pmoe_sf4d_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    // TOKT 128 (FERRITE_PMOE_T128): one weight pass (load + SF4D unpack) feeds 16 token fragments instead of 8; every token's
    // sum runs over the same K steps in the same order, so the result is identical.
    constexpr int TOK = TOKT, CT = TOKT / 8, BR = 128;
    constexpr int K = GU ? Q4_D : Q4_MOE_I;
    constexpr int NSTR = K / 512, NSTEPS = NSTR * 8;
    constexpr int SB = (BITS == 6) ? 160 : 144;
    constexpr size_t ROW_B = (size_t)NSTR * SB;
    __shared__ int srow[TOK];
    __shared__ __align__(16) bf16 sX[2][TOK][72]; // 2 x 64 x 72 bf16 = 18.4 KiB SMEM (16B-aligned, bank-conflict-free!)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint32_t lut0 = (BITS == 6) ? SF4D_CB64[lane] : SF4D_CB32[lane];
    const uint32_t lut1 = (BITS == 6) ? SF4D_CB64[lane + 32] : 0u;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t *W, *Ws; float ws2;
    if (GU) { if (nb0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
    else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
    const int row_base = GU ? (nb0 % Q4_MOE_I) : nb0;
    const int rA = row_base + warp * 16 + g, rB = rA + 8;
    const uint8_t* wA_base = W + (size_t)rA * ROW_B;
    const uint8_t* wB_base = W + (size_t)rB * ROW_B;
    const uint8_t* sA_base = Ws + (size_t)rA * (K >> 6);
    const uint8_t* sB_base = Ws + (size_t)rB * (K >> 6);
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
        auto stage_x = [&](int step, int buf) {
            const int kb = step * 64;
#pragma unroll
            for (int rep = 0; rep < TOK / 32; rep++) {
                const int idx = tid + rep * 256;
                const int tok = idx >> 3, ch = idx & 7, o = srow[tok];
                cp16(&sX[buf][tok][ch * 8], X + (o >= 0 ? (size_t)o : 0) + kb + ch * 8, tok < ntile * 8 && o >= 0);
            }
            cp_commit();
        };
        // raw weight words of one K step: [0] lo A, [1] lo B, [2] hi byte A, [3] hi byte B, [4] scale A, [5] scale B
        auto ldw = [&](int step, uint32_t* r) {
            const int st = step >> 3, s64 = step & 7, ls = s64 * 4 + t;
            const uint8_t* pA = wA_base + (size_t)st * SB;
            const uint8_t* pB = wB_base + (size_t)st * SB;
            r[0] = lds4(pA + 4 * ls); r[1] = lds4(pB + 4 * ls);
            const int ho = BITS == 6 ? ls : (ls >> 1);
            r[2] = lds1(pA + 128 + ho); r[3] = lds1(pB + 128 + ho);
            r[4] = lds1(sA_base + step); r[5] = lds1(sB_base + step);
        };
        uint32_t wcur[6], wnxt[6];
        if constexpr (PF != 0) ldw(0, wnxt);
        stage_x(0, 0);
#pragma unroll 1
        for (int step = 0; step < NSTEPS; step++) {
            // FERRITE_PMOE_PF: the weight words of step+1 are requested before this step's wait and math (they do not
            // depend on shared memory), so their global-load latency overlaps the current step's mma work.
            if constexpr (PF != 0) {
#pragma unroll
                for (int i = 0; i < 6; i++) wcur[i] = wnxt[i];
                if (step + 1 < NSTEPS) ldw(step + 1, wnxt);
            }
            if (step + 1 < NSTEPS) stage_x(step + 1, (step + 1) & 1);
            else cp_commit();
            cp_wait<1>();
            __syncthreads();
            const int s64 = step & 7, buf = step & 1;
            const int ls = s64 * 4 + t;
            if constexpr (PF == 0) ldw(step, wcur);
            const uint32_t wloA = wcur[0], wloB = wcur[1];
            uint32_t whiA, whiB;
            if constexpr (BITS == 6) {
                whiA = wcur[2]; whiB = wcur[3];
            } else {
                const uint32_t hA = wcur[2], hB = wcur[3];
                whiA = (ls & 1) ? (hA >> 4) : (hA & 0xfu);
                whiB = (ls & 1) ? (hB >> 4) : (hB & 0xfu);
            }
            const float scA = sf4d_e4m3_f32(wcur[4]), scB = sf4d_e4m3_f32(wcur[5]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                sf4d_unpack4<BITS>(wloA, whiA, q, scA, lut0, lut1, a0, a1, a2, a3);
                sf4d_unpack4<BITS>(wloB, whiB, q, scB, lut0, lut1, b0, b1, b2, b3);
                __nv_bfloat162 va0 = __floats2bfloat162_rn(a0, a1), va1 = __floats2bfloat162_rn(a2, a3);
                __nv_bfloat162 vb0 = __floats2bfloat162_rn(b0, b1), vb1 = __floats2bfloat162_rn(b2, b3);
                const uint32_t u00 = *reinterpret_cast<uint32_t*>(&va0), u02 = *reinterpret_cast<uint32_t*>(&va1);
                const uint32_t u01 = *reinterpret_cast<uint32_t*>(&vb0), u03 = *reinterpret_cast<uint32_t*>(&vb1);
                const int xoff = t * 16 + q * 4;
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    if (c >= ntile) break;
                    const uint2 x2 = *reinterpret_cast<const uint2*>(&sX[buf][c * 8 + g][xoff]);
                    mma16816(acc[c], u00, u01, u02, u03, x2.x, x2.y);
                }
            }
            __syncthreads();
        }
        cp_wait<0>();
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
    }
}
#define PMOE_SF(B, GU) extern "C" __global__ void __launch_bounds__(256) tc_pmoe_sf4d##B##_g##GU( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_pmoe_sf4d_impl<B, GU>(ep, ent, nexp, prs, X, Y, bfo); } \
    extern "C" __global__ void __launch_bounds__(256, 4) tc_pmoe_sf4d##B##_g##GU##_pf( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_pmoe_sf4d_impl<B, GU, 1>(ep, ent, nexp, prs, X, Y, bfo); } \
    extern "C" __global__ void __launch_bounds__(256) tc_pmoe_sf4d##B##_g##GU##_t128( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_pmoe_sf4d_impl<B, GU, 0, 128>(ep, ent, nexp, prs, X, Y, bfo); } \
    extern "C" __global__ void __launch_bounds__(256) tc_pmoe_sf4d##B##_g##GU##_pf_t128( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY tc_pmoe_sf4d_impl<B, GU, 1, 128>(ep, ent, nexp, prs, X, Y, bfo); }
PMOE_SF(5, 1) PMOE_SF(5, 0) PMOE_SF(6, 1) PMOE_SF(6, 0)

// ============================================================================================================
// SFK (FERRITE_SF4D_K=1): tensor-core SF4D64 decode/verify experts for M <= 31, one kernel family for every M
// (each token column is the same mma + fmaf sequence whatever the pass size, so rows stay invariant).
// Why: the SIMT kernels above spend ~20 ALU ops per 4 weights (I2F + FMUL + sign per weight, then FMA per row),
// so they are issue-bound at 50-60 % of DRAM bandwidth. Here a weight quad costs one conflict-free LDS.64 from a
// 16-way bank-replicated bf16 magnitude table + ~10 integer ops (signs via one IMAD each), the MACs go to mma.sync,
// and the group-64 E4M3 scale is applied to the fp32 accumulator once per 64 k (exact bf16 magnitudes, no
// per-weight scale rounding). Every lane issues all its weight loads up front (5.4 KB per warp in flight).
// gu: grid (16, ny) x 256; CTA = 32 rows of gate+up, warp = (16-row half, K-quarter); fixed-order K-quarter
//     reduction in SMEM, SwiGLU, then the H_32 rotation of the 32 activations is fused into the store, so
//     eact leaves the kernel already rotated (dn needs no H_32 and no SMEM staging).
// dn: grid (16, ny) x 256; CTA = 128 rows, warp = 16 rows x K=512, B fragments straight from the rotated eact.
// ============================================================================================================
__device__ uint32_t g_sfk_lut[2048]; // [64 shapes][16 bank replicas][2 words]: bf16x2 (m0,m1), (m2,m3), integers 0..255 (exact)
extern "C" __global__ void sfk_init_lut() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    const uint32_t m = SF4D_CB64[i >> 5];
    const uint32_t sh = (i & 1) ? 16u : 0u;
    const uint32_t b0 = (m >> sh) & 0xffu, b1 = (m >> (sh + 8u)) & 0xffu;
    g_sfk_lut[i] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn((float)b0)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn((float)b1)) << 16);
}
__device__ __forceinline__ void sfk_load_lut(uint32_t* s_lut, int tid, int nthr) {
    const uint4* src = reinterpret_cast<const uint4*>(g_sfk_lut);
    uint4* dst = reinterpret_cast<uint4*>(s_lut);
    for (int i = tid; i < 512; i += nthr) dst[i] = src[i];
}
// One weight quad -> mma A words (bf16x2 lo = weights 0,1; hi = weights 2,3), unscaled signed magnitudes. Split in two
// ordered PTX blocks so the compiler cannot hoist 64 address/sign computations to the kernel top (it did, and spilled):
// sfk_lds: LUT gather (L = w_lo word of the stripe-lane, hh = its w_hi byte << 11, lut = this lane's replica base);
// sfk_sgn: XOR the 4 sign bits (w_lo bits 4q..4q+3) into the bf16 sign positions with one IMAD per word.
__device__ __forceinline__ uint2 sfk_lds(uint32_t L, uint32_t hh, int q, uint32_t lut) {
    uint2 v;
    asm volatile("{\n\t.reg .b32 t0, t1;\n\t"
                 "shr.b32 t0, %2, %4;\n\tand.b32 t0, t0, 0x780;\n\t"
                 "shr.b32 t1, %3, %5;\n\tand.b32 t1, t1, 0x1800;\n\t"
                 "or.b32 t0, t0, t1;\n\tadd.u32 t0, t0, %6;\n\t"
                 "ld.shared.v2.u32 {%0,%1}, [t0];\n\t}"
                 : "=r"(v.x), "=r"(v.y) : "r"(L), "r"(hh), "r"(9 + 4 * q), "r"(2 * q), "r"(lut));
    return v;
}
__device__ __forceinline__ void sfk_sgn(uint2 v, uint32_t L, int q, uint32_t& lo, uint32_t& hi) {
    asm volatile("{\n\t.reg .b32 x, m;\n\t"
                 "shr.b32 x, %2, %5;\n\tand.b32 x, x, 15;\n\t"
                 "mul.lo.u32 m, x, 0x40008000;\n\tand.b32 m, m, 0x80008000;\n\txor.b32 %0, %3, m;\n\t"
                 "mul.lo.u32 m, x, 0x10002000;\n\tand.b32 m, m, 0x80008000;\n\txor.b32 %1, %4, m;\n\t}"
                 : "=r"(lo), "=r"(hi) : "r"(L), "r"(v.x), "r"(v.y), "r"(4 * q));
}
__device__ __forceinline__ void sfk_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 sfk_ldx(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float sfk_sc(uint2 w, int s) { return sf4d_e4m3_f32(((s < 4 ? w.x : w.y) >> (8 * (s & 3))) & 0xffu); }

// Stage this warp's w_lo bytes (nrows rows x 128 B) into SMEM with coalesced 16 B cp.async (8 lanes = one full 128 B row),
// chunk c of row r stored at chunk c ^ (r & 7) so the per-lane strided word reads (row g, word 4s+t) are bank-conflict-free.
// Two commit groups: chunks 0..3 (scale groups 0..3) then 4..7.
__device__ __forceinline__ void sfk_stage(uint32_t sbase, const uint8_t* b0, const uint8_t* b1, int stride, int nrows, int lane) {
#pragma unroll
    for (int half = 0; half < 2; half++) {
        for (int i = lane; i < nrows * 4; i += 32) {
            const int r = i >> 2, c = half * 4 + (i & 3);
            const uint32_t d = sbase + r * 128 + 16 * (c ^ (r & 7));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(((r < 16) ? b0 : b1) + (size_t)(r & 15) * stride + 16 * c) : "memory");
        }
        cp_commit();
    }
}
__device__ __forceinline__ uint32_t sfk_ldlo(uint32_t sbase, int r, int s, int t) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(sbase + r * 128 + 16 * (s ^ (r & 7)) + 4 * t));
    return v;
}
__device__ __forceinline__ uint32_t sfk_hc(const uint4& h0, const uint4& h1, int h, uint32_t sel) {
    const uint32_t a = h ? h1.x : h0.x, b = h ? h1.y : h0.y, c = h ? h1.z : h0.z, d = h ? h1.w : h0.w;
    return __byte_perm(__byte_perm(a, b, sel), __byte_perm(c, d, sel), 0x5410);
}

template <int NT>
__device__ __forceinline__ void sfk_gu_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, bf16* __restrict__ eact) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint32_t s_lut[2048];
    __shared__ __align__(16) uint8_t s_buf[8 * 32 * 128]; // w_lo staging (4 KB/warp); reused as the K-quarter reduction buffer
    __shared__ int s_rows[NT * 8], s_ks[NT * 8];
    static_assert(8 * 2 * NT * 16 * 8 * 4 <= 8 * 32 * 128, "reduction buffer must fit the staging buffer");
    float (*s_red)[2][NT][16][8] = reinterpret_cast<float (*)[2][NT][16][8]>(s_buf);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int kq = warp >> 1, rh = warp & 1;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = min(ent[3 * blockIdx.y + 2], NT * 8);
    const ExpPtr* E = ep + e;
    constexpr int ROWB = Q4_D * 5 / 16;
    const int r0 = blockIdx.x * 32 + rh * 16;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(s_buf) + warp * 4096;
    // staged row rr = mt*8 + j: rows 0..15 gate r0+rr, rows 16..31 up r0+rr-16
    sfk_stage(sbase, E->gc + (size_t)r0 * ROWB + kq * 160, E->uc + (size_t)r0 * ROWB + kq * 160, ROWB, 32, lane);
    uint32_t hc[4][2];
    uint2 scw[4];
    {
        const uint32_t sel = (uint32_t)t | ((uint32_t)(t + 4) << 4);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            const int row = r0 + g + (mt & 1) * 8;
            const uint8_t* cb = ((mt < 2) ? E->gc : E->uc) + (size_t)row * ROWB + kq * 160;
            const uint4 h0 = ldw16(cb + 128), h1 = ldw16(cb + 144);
            scw[mt] = ldw8(((mt < 2) ? E->gs : E->us) + (size_t)row * (Q4_D >> 6) + kq * 8);
            hc[mt][0] = sfk_hc(h0, h1, 0, sel); hc[mt][1] = sfk_hc(h0, h1, 1, sel);
        }
    }
    sfk_load_lut(s_lut, tid, 256);
    const uint32_t lut = (uint32_t)__cvta_generic_to_shared(s_lut) + 8u * (lane & 15);
    const float sc_g = E->wg, sc_u = E->wu;
    const int nc = cnt;
    if (tid < NT * 8) {
        if (tid < nc) { const int p = prs[start + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
        else { s_rows[tid] = 0; s_ks[tid] = 0; }
    }
    __syncthreads();
    const bf16* xp[NT];
    bool xv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { xv[j] = (j * 8 + g) < nc; xp[j] = X + (size_t)s_rows[j * 8 + g] * Q4_D + kq * 512 + 16 * t; }
    float acc[2][NT][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][j][c] = 0.f;
    uint4 xn[NT][2];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (xv[j]) { xn[j][0] = sfk_ldx(xp[j]); xn[j][1] = sfk_ldx(xp[j] + 8); }
        else { xn[j][0] = make_uint4(0u, 0u, 0u, 0u); xn[j][1] = xn[j][0]; }
    }
#pragma unroll
    for (int s = 0; s < 8; s++) {
        if (s == 0) { cp_wait<1>(); __syncwarp(); }
        if (s == 4) { cp_wait<0>(); __syncwarp(); }
        uint4 xb[NT][2];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            xb[j][0] = xn[j][0]; xb[j][1] = xn[j][1];
            if (s + 1 < 8 && xv[j]) { xn[j][0] = sfk_ldx(xp[j] + 64 * (s + 1)); xn[j][1] = sfk_ldx(xp[j] + 64 * (s + 1) + 8); }
        }
        uint32_t L[4], hh[4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            L[mt] = sfk_ldlo(sbase, mt * 8 + g, s, t);
            hh[mt] = ((hc[mt][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11;
        }
        float tmp[2][NT][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) tmp[a][j][c] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint2 lv[4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) lv[mt] = sfk_lds(L[mt], hh[mt], q, lut);
            uint32_t ga0, ga2, gb0, gb2, ua0, ua2, ub0, ub2;
            sfk_sgn(lv[0], L[0], q, ga0, ga2);
            sfk_sgn(lv[1], L[1], q, gb0, gb2);
            sfk_sgn(lv[2], L[2], q, ua0, ua2);
            sfk_sgn(lv[3], L[3], q, ub0, ub2);
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const uint32_t b0 = (q & 2) ? ((q & 1) ? xb[j][1].z : xb[j][1].x) : ((q & 1) ? xb[j][0].z : xb[j][0].x);
                const uint32_t b1 = (q & 2) ? ((q & 1) ? xb[j][1].w : xb[j][1].y) : ((q & 1) ? xb[j][0].w : xb[j][0].y);
                sfk_mma(tmp[0][j], ga0, gb0, ga2, gb2, b0, b1);
                sfk_mma(tmp[1][j], ua0, ub0, ua2, ub2, b0, b1);
            }
        }
        const float sgA = sfk_sc(scw[0], s), sgB = sfk_sc(scw[1], s), suA = sfk_sc(scw[2], s), suB = sfk_sc(scw[3], s);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[0][j][0] = fmaf(tmp[0][j][0], sgA, acc[0][j][0]); acc[0][j][1] = fmaf(tmp[0][j][1], sgA, acc[0][j][1]);
            acc[0][j][2] = fmaf(tmp[0][j][2], sgB, acc[0][j][2]); acc[0][j][3] = fmaf(tmp[0][j][3], sgB, acc[0][j][3]);
            acc[1][j][0] = fmaf(tmp[1][j][0], suA, acc[1][j][0]); acc[1][j][1] = fmaf(tmp[1][j][1], suA, acc[1][j][1]);
            acc[1][j][2] = fmaf(tmp[1][j][2], suB, acc[1][j][2]); acc[1][j][3] = fmaf(tmp[1][j][3], suB, acc[1][j][3]);
        }
    }
    __syncthreads(); // every warp is done with its staged weights before the buffer becomes s_red
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int j = 0; j < NT; j++) {
            s_red[warp][a][j][g][2 * t] = acc[a][j][0];
            s_red[warp][a][j][g][2 * t + 1] = acc[a][j][1];
            s_red[warp][a][j][g + 8][2 * t] = acc[a][j][2];
            s_red[warp][a][j][g + 8][2 * t + 1] = acc[a][j][3];
        }
    __syncthreads();
    // Epilogue: warp w takes tokens w, w+8, ...; lane = unit row 0..31. Fixed K-quarter order 0,1,2,3.
    for (int tk = warp; tk < nc; tk += 8) {
        const int h = lane >> 4, rr = lane & 15, j = tk >> 3, n = tk & 7;
        float vg = s_red[h][0][j][rr][n], vu = s_red[h][1][j][rr][n];
        vg += s_red[2 + h][0][j][rr][n]; vu += s_red[2 + h][1][j][rr][n];
        vg += s_red[4 + h][0][j][rr][n]; vu += s_red[4 + h][1][j][rr][n];
        vg += s_red[6 + h][0][j][rr][n]; vu += s_red[6 + h][1][j][rr][n];
        const float gg = warp_bfr(vg * sc_g), uu = warp_bfr(vu * sc_u);
        float v = __bfloat162float(__float2bfloat16_rn(warp_bfr(gg / (1.0f + __expf(-gg))) * uu));
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (o - v) : (v + o);
        }
        eact[(size_t)s_rows[tk] * Q4_ACT_TOT + s_ks[tk] * Q4_MOE_I + blockIdx.x * 32 + lane] = __float2bfloat16_rn(v * 0.1767766952966369f);
    }
}
#define SFK_GU(NT) extern "C" __global__ void __launch_bounds__(256, 2) tc_sfk_gu_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) { \
    PDL_ENTRY sfk_gu_impl<NT>(ep, ent, nexp, prs, X, eact); }
SFK_GU(1) SFK_GU(2) SFK_GU(3) SFK_GU(4)

// X = H_32-rotated eact (written by tc_sfk_gu_nt*). CTA = 128 rows, warp = 16 rows x K = 512.
template <int NT>
__device__ __forceinline__ void sfk_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    __shared__ __align__(16) uint32_t s_lut[2048];
    __shared__ __align__(16) uint8_t s_buf[8 * 16 * 128];
    __shared__ int s_rows[NT * 8], s_ks[NT * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = min(ent[3 * blockIdx.y + 2], NT * 8);
    const ExpPtr* E = ep + e;
    const int n0 = blockIdx.x * 128 + warp * 16;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(s_buf) + warp * 2048;
    sfk_stage(sbase, E->dc + (size_t)n0 * 160, E->dc + (size_t)n0 * 160, 160, 16, lane);
    uint32_t hc[2][2];
    uint2 scw[2];
    {
        const uint32_t sel = (uint32_t)t | ((uint32_t)(t + 4) << 4);
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            const int row = n0 + g + mt * 8;
            const uint8_t* cb = E->dc + (size_t)row * 160;
            const uint4 h0 = ldw16(cb + 128), h1 = ldw16(cb + 144);
            scw[mt] = ldw8(E->ds + (size_t)row * 8);
            hc[mt][0] = sfk_hc(h0, h1, 0, sel); hc[mt][1] = sfk_hc(h0, h1, 1, sel);
        }
    }
    sfk_load_lut(s_lut, tid, 256);
    const uint32_t lut = (uint32_t)__cvta_generic_to_shared(s_lut) + 8u * (lane & 15);
    const float sc_d = E->wd;
    const int nc = cnt;
    if (tid < NT * 8) {
        if (tid < nc) { const int p = prs[start + tid]; s_rows[tid] = p / Q4_TOPK; s_ks[tid] = p % Q4_TOPK; }
        else { s_rows[tid] = 0; s_ks[tid] = 0; }
    }
    __syncthreads();
    const bf16* xp[NT];
    bool xv[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { xv[j] = (j * 8 + g) < nc; xp[j] = X + (size_t)s_rows[j * 8 + g] * Q4_ACT_TOT + s_ks[j * 8 + g] * Q4_MOE_I + 16 * t; }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int c = 0; c < 4; c++) acc[j][c] = 0.f;
    uint4 xn[NT][2];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (xv[j]) { xn[j][0] = sfk_ldx(xp[j]); xn[j][1] = sfk_ldx(xp[j] + 8); }
        else { xn[j][0] = make_uint4(0u, 0u, 0u, 0u); xn[j][1] = xn[j][0]; }
    }
#pragma unroll
    for (int s = 0; s < 8; s++) {
        if (s == 0) { cp_wait<1>(); __syncwarp(); }
        if (s == 4) { cp_wait<0>(); __syncwarp(); }
        uint4 xb[NT][2];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            xb[j][0] = xn[j][0]; xb[j][1] = xn[j][1];
            if (s + 1 < 8 && xv[j]) { xn[j][0] = sfk_ldx(xp[j] + 64 * (s + 1)); xn[j][1] = sfk_ldx(xp[j] + 64 * (s + 1) + 8); }
        }
        const uint32_t LA = sfk_ldlo(sbase, g, s, t), LB = sfk_ldlo(sbase, g + 8, s, t);
        const uint32_t hA = ((hc[0][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11, hB = ((hc[1][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11;
        float tmp[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) tmp[j][c] = 0.f;
        uint2 lv[4][2];
#pragma unroll
        for (int q = 0; q < 4; q++) { lv[q][0] = sfk_lds(LA, hA, q, lut); lv[q][1] = sfk_lds(LB, hB, q, lut); }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t a0, a2, b0w, b2w;
            sfk_sgn(lv[q][0], LA, q, a0, a2);
            sfk_sgn(lv[q][1], LB, q, b0w, b2w);
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const uint32_t x0 = (q & 2) ? ((q & 1) ? xb[j][1].z : xb[j][1].x) : ((q & 1) ? xb[j][0].z : xb[j][0].x);
                const uint32_t x1 = (q & 2) ? ((q & 1) ? xb[j][1].w : xb[j][1].y) : ((q & 1) ? xb[j][0].w : xb[j][0].y);
                sfk_mma(tmp[j], a0, b0w, a2, b2w, x0, x1);
            }
        }
        const float sA = sfk_sc(scw[0], s), sB = sfk_sc(scw[1], s);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            acc[j][0] = fmaf(tmp[j][0], sA, acc[j][0]); acc[j][1] = fmaf(tmp[j][1], sA, acc[j][1]);
            acc[j][2] = fmaf(tmp[j][2], sB, acc[j][2]); acc[j][3] = fmaf(tmp[j][3], sB, acc[j][3]);
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int j2 = 0; j2 < 2; j2++) {
            const int jj = j * 8 + 2 * t + j2;
            if (jj < nc) {
                const size_t yb = ((size_t)s_rows[jj] * (bfo ? Q4_TOPK : Q4_NSLOTS) + s_ks[jj]) * Q4_D + n0;
                ysto(Y, yb + g, acc[j][j2] * sc_d, bfo);
                ysto(Y, yb + g + 8, acc[j][2 + j2] * sc_d, bfo);
            }
        }
}
#define SFK_DN(NT) extern "C" __global__ void __launch_bounds__(256, 3) tc_sfk_dn_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY sfk_dn_impl<NT>(ep, ent, nexp, prs, X, Y, bfo); }
SFK_DN(1) SFK_DN(2) SFK_DN(3) SFK_DN(4)

// (A per-warp persistent dn with a 2-slot ring and synchronous w_hi/scale loads per unit was tried: 121-165 GB/s, no gain.)

// ============================================================================================================
// SFP (FERRITE_SF4D_P=1): persistent, warp-specialised streaming versions of the SFK decode/verify experts (M <= 31).
// Why: SFK CTAs are short-lived (21-42 KB of weights each); every CTA walks nexp -> ent -> ep[e] before its first weight
// byte is requested, then issues everything, waits, and only then computes, so DRAM sees bursts with gaps.
// Here one CTA per SM runs a producer warp that resolves each upcoming work unit's expert pointers and streams the unit
// (bulk async copies, one per weight row, into a padded bank-conflict-free SMEM layout) into an NSLOT ring guarded by
// mbarriers, while 8 consumer warps decode + mma the previous unit. A unit is exactly one SFK CTA's work, computed with
// the same instruction sequence and the same fixed K-quarter reduction order, so outputs are bit-identical to SFK and
// independent of M (row invariance holds) and of the unit -> CTA assignment.
// ============================================================================================================
__device__ __forceinline__ void sfp_mb_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void sfp_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void sfp_arrive_tx(uint32_t a, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory"); }
__device__ __forceinline__ void sfp_wait(uint32_t a, uint32_t par) {
    asm volatile("{\n\t.reg .pred p;\n\tSFPW_%=:\n\t"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
                 "@!p bra SFPW_%=;\n\t}" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void sfp_bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t sfp_ld32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint2 sfp_ld64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ uint4 sfp_ld128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ void sfp_cbar() { asm volatile("bar.sync 1, 256;" ::: "memory"); } // consumer warps only

// ---- down: unit = (entry, 128-row block) = 20 KB codes + 1 KB scales; row r of the unit at r * 176 (conflict-free) ----
// The unit's 128 x 160 B rows arrive with one 20 KB bulk copy (rows g and g+4 share banks on the w_lo word loads: 2-way,
// cheaper than 128 row copies into a padded layout, which measured 30 % slower). The eact rows of the unit's first 8 tokens
// are staged too (one 1 KB copy per token, 1040 B stride = conflict-free 16 B loads): dn has little math per step, so the
// per-step L2 latency of loading X from global capped it at 150-185 GB/s for M >= 16; token tiles 1..3 (rare) still
// load from global one step ahead.
constexpr int SFP_GU_RS = 656, SFP_GU_CODE = 64 * SFP_GU_RS, SFP_GU_SLOT = SFP_GU_CODE + 2048;
constexpr int SFP_META = 40, SFP_DN_CODE = 128 * 160, SFP_DN_XOFF = SFP_DN_CODE + 1024, SFP_DN_XRS = 1040;
__host__ __device__ constexpr int sfp_dn_slot(int xs) { return SFP_DN_XOFF + xs * 8 * SFP_DN_XRS; }
__host__ __device__ constexpr int sfp_dn_smem(int ns, int xs) { return 8192 + ns * sfp_dn_slot(xs) + ns * SFP_META * 4 + 2 * ns * 8; }
__device__ __forceinline__ uint4 sff_ldx(const void* p) { // eact written by this same kernel (fused path): coherent L2 load
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// opt-dec2 FERRITE_SFF=3: next unit of the dynamic (work-stealing) schedule; lane 0 of the producer warp draws, broadcasts
__device__ __forceinline__ int sff_next(int* ctr, int P, int lane) { int v = 0; if (lane == 0) v = P + atomicAdd(ctr, 1); return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ int sff_ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
template <int NT, int NSLOT, int XS, int FU = 0>
__device__ __forceinline__ void sfp_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo, int* __restrict__ done = nullptr, const int i0 = 0, const int v0 = 0) {
    extern __shared__ __align__(128) uint8_t sfp_sm[];
    // FU == 2 (opt-dec2 FERRITE_SFF=2): continue in the gate/up ring (2 slots of SFP_GU_SLOT) without re-initialising it;
    // i0 = units this CTA already pushed through the ring in the gate/up phase.
    constexpr int SLOT = FU >= 2 ? SFP_GU_SLOT : sfp_dn_slot(XS);
    static_assert(FU < 2 || (NSLOT == 2 && sfp_dn_slot(XS) <= SFP_GU_SLOT), "unified ring");
    uint32_t* s_lut = reinterpret_cast<uint32_t*>(sfp_sm);
    int* s_meta = reinterpret_cast<int*>(sfp_sm + 8192 + NSLOT * SLOT); // per slot: [0] nc, [1] wd bits, [8..39] prs
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sfp_sm);
    const uint32_t slot0 = sb + 8192, bar0 = sb + 8192 + NSLOT * SLOT + NSLOT * SFP_META * 4; // full[ns], empty[ns]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int P = gridDim.x;
    if constexpr (FU < 2) {
    if (tid < NSLOT) { sfp_mb_init(bar0 + 8 * tid, 32); sfp_mb_init(bar0 + 8 * (NSLOT + tid), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    sfk_load_lut(s_lut, tid, 288);
    __syncthreads();
    PDL_WAIT; // setup above overlaps the predecessor's tail; routing and eact are read only after it completed
    }
    const int U = *nexp * 16;
    if (warp == 8) { // producer
        int i = i0;
        // FU 3: v = position in the shared gu|dn unit sequence (dn unit u = v - U), drawn dynamically; others: static stride
        for (int v = FU == 3 ? v0 : U + blockIdx.x; v < 2 * U; i++, v = FU == 3 ? sff_next(done + 1022, P, lane) : v + P) {
            const int u = v - U;
            const int slot = i % NSLOT;
            if (i >= NSLOT) sfp_wait(bar0 + 8 * (NSLOT + slot), ((i / NSLOT) & 1) ^ 1);
            const int ei = u >> 4, rb = u & 15;
            if constexpr (FU >= 2) {
                if (FU == 3 && lane == 0) s_meta[slot * SFP_META + 3] = v;
                // weights do not depend on the gate/up phase: stream them first, then wait for entry ei's eact rows
                const int e = ent[3 * ei], start = ent[3 * ei + 1], cnt = min(ent[3 * ei + 2], NT * 8);
                const ExpPtr* E = ep + e;
                int* m = s_meta + slot * SFP_META;
                const int p = lane < cnt ? prs[start + lane] : 0;
                if (lane < cnt) m[8 + lane] = p;
                if (lane == 0) { m[0] = cnt; m[1] = __float_as_int(E->wd); }
                const int nx = XS ? min(cnt, 8) : 0;
                const uint32_t fb = bar0 + 8 * slot, dst = slot0 + slot * SLOT;
                if (lane == 0) sfp_arrive_tx(fb, SFP_DN_CODE + 1024 + 1024 * nx); else sfp_arrive(fb);
                __syncwarp();
                if (lane == 0) sfp_bulk(dst, E->dc + (size_t)rb * 128 * 160, SFP_DN_CODE, fb);
                if (lane == 1) sfp_bulk(dst + SFP_DN_CODE, E->ds + (size_t)rb * 128 * 8, 1024, fb);
                if (lane == 0) { while (sff_ld_acq(done + ei) < 16) { } if (i == i0) sfftr(6); }
                __syncwarp();
                asm volatile("fence.proxy.async.global;" ::: "memory");
                if (lane < nx) sfp_bulk(dst + SFP_DN_XOFF + lane * SFP_DN_XRS, X + (size_t)(p / Q4_TOPK) * Q4_ACT_TOT + (p % Q4_TOPK) * Q4_MOE_I, 1024, fb);
                continue;
            }
            if constexpr (FU != 0) {
                // fused: this unit's eact rows come from the 16 gu units of entry ei, possibly on other CTAs
                if (lane == 0) { while (sff_ld_acq(done + ei) < 16) { } if (i == 0) sfftr(6); }
                __syncwarp();
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            const int e = ent[3 * ei], start = ent[3 * ei + 1], cnt = min(ent[3 * ei + 2], NT * 8);
            const ExpPtr* E = ep + e;
            int* m = s_meta + slot * SFP_META;
            const int p = lane < cnt ? prs[start + lane] : 0;
            if (lane < cnt) m[8 + lane] = p;
            if (lane == 0) { m[0] = cnt; m[1] = __float_as_int(E->wd); }
            const int nx = XS ? min(cnt, 8) : 0;
            const uint32_t fb = bar0 + 8 * slot, dst = slot0 + slot * SLOT;
            if (lane == 0) sfp_arrive_tx(fb, SFP_DN_CODE + 1024 + 1024 * nx); else sfp_arrive(fb);
            __syncwarp();
            if (lane == 0) sfp_bulk(dst, E->dc + (size_t)rb * 128 * 160, SFP_DN_CODE, fb);
            if (lane == 1) sfp_bulk(dst + SFP_DN_CODE, E->ds + (size_t)rb * 128 * 8, 1024, fb);
            if (lane < nx) sfp_bulk(dst + SFP_DN_XOFF + lane * SFP_DN_XRS, X + (size_t)(p / Q4_TOPK) * Q4_ACT_TOT + (p % Q4_TOPK) * Q4_MOE_I, 1024, fb);
        }
        if constexpr (FU == 3) { // end-of-work sentinel for the consumers
            const int slot = i % NSLOT;
            if (i >= NSLOT) sfp_wait(bar0 + 8 * (NSLOT + slot), ((i / NSLOT) & 1) ^ 1);
            if (lane == 0) s_meta[slot * SFP_META + 3] = -1;
            __syncwarp();
            sfp_arrive(bar0 + 8 * slot);
        }
        return;
    }
    const int g = lane >> 2, t = lane & 3;
    const uint32_t lut = (uint32_t)__cvta_generic_to_shared(s_lut) + 8u * (lane & 15);
    const uint32_t sel = (uint32_t)t | ((uint32_t)(t + 4) << 4);
    int i = i0;
    for (int u = FU == 3 ? 0 : blockIdx.x; FU == 3 || u < U; u += P, i++) {
        const int slot = i % NSLOT;
        sfp_wait(bar0 + 8 * slot, (i / NSLOT) & 1);
        if (FU && i == i0 && tid == 0) sfftr(4);
        const int* m = s_meta + slot * SFP_META;
        if constexpr (FU == 3) { const int v = m[3]; if (v < 0) break; u = v - U; }
        const int nc = m[0];
        const float sc_d = __int_as_float(m[1]);
        const int ntv = (nc + 7) >> 3;
        const int n0 = (u & 15) * 128 + warp * 16;
        const uint32_t base = slot0 + slot * SLOT;
        const uint32_t rA = base + (warp * 16 + g) * 160, rB = rA + 8 * 160;
        const uint32_t xs0 = base + SFP_DN_XOFF + g * SFP_DN_XRS + 32 * t;
        bool xv[NT];
        const bf16* xp[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            xv[j] = (j * 8 + g) < nc;
            const int pr = xv[j] ? m[8 + j * 8 + g] : 0;
            xp[j] = X + (size_t)(pr / Q4_TOPK) * Q4_ACT_TOT + (pr % Q4_TOPK) * Q4_MOE_I + 16 * t;
        }
        int po[NT][2];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) { const int jj = j * 8 + 2 * t + j2; po[j][j2] = jj < nc ? m[8 + jj] : -1; }
        uint4 xn[NT][2];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if ((!XS || j > 0) && xv[j]) { if (FU) { xn[j][0] = sff_ldx(xp[j]); xn[j][1] = sff_ldx(xp[j] + 8); } else { xn[j][0] = sfk_ldx(xp[j]); xn[j][1] = sfk_ldx(xp[j] + 8); } }
            else { xn[j][0] = make_uint4(0u, 0u, 0u, 0u); xn[j][1] = xn[j][0]; }
        }
        uint32_t hc[2][2];
        uint2 scw[2];
        {
            const uint4 a0 = sfp_ld128(rA + 128), a1 = sfp_ld128(rA + 144), b0 = sfp_ld128(rB + 128), b1 = sfp_ld128(rB + 144);
            hc[0][0] = sfk_hc(a0, a1, 0, sel); hc[0][1] = sfk_hc(a0, a1, 1, sel);
            hc[1][0] = sfk_hc(b0, b1, 0, sel); hc[1][1] = sfk_hc(b0, b1, 1, sel);
            scw[0] = sfp_ld64(base + SFP_DN_CODE + (warp * 16 + g) * 8);
            scw[1] = sfp_ld64(base + SFP_DN_CODE + (warp * 16 + g + 8) * 8);
        }
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[j][c] = 0.f;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            uint4 xb[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                if (XS && j == 0) { xb[0][0] = sfp_ld128(xs0 + 128 * s); xb[0][1] = sfp_ld128(xs0 + 128 * s + 16); continue; }
                xb[j][0] = xn[j][0]; xb[j][1] = xn[j][1];
                if (s + 1 < 8 && xv[j]) {
                    if (FU) { xn[j][0] = sff_ldx(xp[j] + 64 * (s + 1)); xn[j][1] = sff_ldx(xp[j] + 64 * (s + 1) + 8); }
                    else { xn[j][0] = sfk_ldx(xp[j] + 64 * (s + 1)); xn[j][1] = sfk_ldx(xp[j] + 64 * (s + 1) + 8); }
                }
            }
            const uint32_t LA = sfp_ld32(rA + 16 * s + 4 * t), LB = sfp_ld32(rB + 16 * s + 4 * t);
            const uint32_t hA = ((hc[0][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11, hB = ((hc[1][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11;
            float tmp[NT][4];
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) tmp[j][c] = 0.f;
            uint2 lv[4][2];
#pragma unroll
            for (int q = 0; q < 4; q++) { lv[q][0] = sfk_lds(LA, hA, q, lut); lv[q][1] = sfk_lds(LB, hB, q, lut); }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a0, a2, b0w, b2w;
                sfk_sgn(lv[q][0], LA, q, a0, a2);
                sfk_sgn(lv[q][1], LB, q, b0w, b2w);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j >= ntv) break; // token tiles with no routed token (warp-uniform): skip
                    const uint32_t x0 = (q & 2) ? ((q & 1) ? xb[j][1].z : xb[j][1].x) : ((q & 1) ? xb[j][0].z : xb[j][0].x);
                    const uint32_t x1 = (q & 2) ? ((q & 1) ? xb[j][1].w : xb[j][1].y) : ((q & 1) ? xb[j][0].w : xb[j][0].y);
                    sfk_mma(tmp[j], a0, b0w, a2, b2w, x0, x1);
                }
            }
            const float sA = sfk_sc(scw[0], s), sB = sfk_sc(scw[1], s);
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[j][0] = fmaf(tmp[j][0], sA, acc[j][0]); acc[j][1] = fmaf(tmp[j][1], sA, acc[j][1]);
                acc[j][2] = fmaf(tmp[j][2], sB, acc[j][2]); acc[j][3] = fmaf(tmp[j][3], sB, acc[j][3]);
            }
        }
        __syncwarp();
        if (lane == 0) sfp_arrive(bar0 + 8 * (NSLOT + slot)); // slot free for the producer
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int p = po[j][j2];
                if (p >= 0) {
                    const size_t yb = ((size_t)(p / Q4_TOPK) * (bfo ? Q4_TOPK : Q4_NSLOTS) + (p % Q4_TOPK)) * Q4_D + n0;
                    ysto(Y, yb + g, acc[j][j2] * sc_d, bfo);
                    ysto(Y, yb + g + 8, acc[j][2 + j2] * sc_d, bfo);
                }
            }
    }
    if constexpr (FU != 0) {
        // last CTA out resets the per-entry counters for the next launch (all spins of this launch are over by then)
        sfp_cbar();
        if (tid == 0) sfftr(5);
        if (tid == 0) {
            __threadfence();
            if (atomicAdd(done + 1023, 1) == (int)gridDim.x - 1) {
                if (g_sfftr) g_sfftr_n++;
                const int ne = *nexp;
                for (int k = 0; k < ne; k++) done[k] = 0;
                done[1022] = 0;
                done[1023] = 0;
                __threadfence();
            }
        }
    }
}
#define SFP_DN(NT, NS, XS, SUF) extern "C" __global__ void __launch_bounds__(288, 1) tc_sfp_dn##SUF##_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_LAUNCH; sfp_dn_impl<NT, NS, XS>(ep, ent, nexp, prs, X, Y, bfo); }
SFP_DN(1, 3, 1, ) SFP_DN(2, 3, 1, ) SFP_DN(3, 3, 1, ) SFP_DN(4, 3, 1, )

// ---- gate+up: unit = (entry, 32-row block) = 32 gate + 32 up rows x 640 B + 2 KB scales; row r at r * 656 ----
__host__ __device__ constexpr int sfp_gu_smem(int ns) { return 8192 + ns * SFP_GU_SLOT + ns * SFP_META * 4 + 2 * ns * 8; }
template <int NT, int NSLOT, int FU = 0>
__device__ __forceinline__ void sfp_gu_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, bf16* __restrict__ eact, int* __restrict__ done = nullptr, int* st = nullptr) {
    extern __shared__ __align__(128) uint8_t sfp_sm[];
    static_assert(8 * 2 * NT * 16 * 8 * 4 <= SFP_GU_SLOT, "reduction buffer must fit a slot");
    uint32_t* s_lut = reinterpret_cast<uint32_t*>(sfp_sm);
    int* s_meta = reinterpret_cast<int*>(sfp_sm + 8192 + NSLOT * SFP_GU_SLOT); // per slot: [0] nc, [1] wg, [2] wu, [8..39] prs
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sfp_sm);
    const uint32_t slot0 = sb + 8192, bar0 = sb + 8192 + NSLOT * SFP_GU_SLOT + NSLOT * SFP_META * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int P = gridDim.x;
    constexpr int ROWB = Q4_D * 5 / 16; // 640
    if (tid < NSLOT) { sfp_mb_init(bar0 + 8 * tid, 32); sfp_mb_init(bar0 + 8 * (NSLOT + tid), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    sfk_load_lut(s_lut, tid, 288);
    __syncthreads();
    PDL_WAIT; if (FU && tid == 0) sfftr(1); // (trace)
    // // setup above overlaps the predecessor's tail; routing is read only after it completed
    const int U = *nexp * 16;
    if (warp == 8) { // producer
        int i = 0;
        int u = blockIdx.x;
        for (; u < U; i++, u = FU == 3 ? sff_next(done + 1022, P, lane) : u + P) {
            const int slot = i % NSLOT;
            if (i >= NSLOT) sfp_wait(bar0 + 8 * (NSLOT + slot), ((i / NSLOT) & 1) ^ 1);
            const int ei = u >> 4, rb = u & 15;
            if (FU == 3 && lane == 0) s_meta[slot * SFP_META + 3] = u;
            const int e = ent[3 * ei], start = ent[3 * ei + 1], cnt = min(ent[3 * ei + 2], NT * 8);
            const ExpPtr* E = ep + e;
            const uint8_t* gc = E->gc + (size_t)rb * 32 * ROWB;
            const uint8_t* uc = E->uc + (size_t)rb * 32 * ROWB;
            int* m = s_meta + slot * SFP_META;
            if (lane < cnt) m[8 + lane] = prs[start + lane];
            if (lane == 0) { m[0] = cnt; m[1] = __float_as_int(E->wg); m[2] = __float_as_int(E->wu); }
            const uint32_t fb = bar0 + 8 * slot, dst = slot0 + slot * SFP_GU_SLOT;
            if (lane == 0) sfp_arrive_tx(fb, 64 * ROWB + 2048); else sfp_arrive(fb);
            __syncwarp();
            sfp_bulk(dst + lane * SFP_GU_RS, gc + lane * ROWB, ROWB, fb);
            sfp_bulk(dst + (32 + lane) * SFP_GU_RS, uc + lane * ROWB, ROWB, fb);
            if (lane == 0) sfp_bulk(dst + SFP_GU_CODE, E->gs + (size_t)rb * 32 * 32, 1024, fb);
            if (lane == 1) sfp_bulk(dst + SFP_GU_CODE + 1024, E->us + (size_t)rb * 32 * 32, 1024, fb);
        }
        if constexpr (FU == 3) { st[0] = u; st[1] = i; }
        if constexpr (FU == 0) return;
    } else {
    const int g = lane >> 2, t = lane & 3, kq = warp >> 1, rh = warp & 1;
    const uint32_t lut = (uint32_t)__cvta_generic_to_shared(s_lut) + 8u * (lane & 15);
    const uint32_t sel = (uint32_t)t | ((uint32_t)(t + 4) << 4);
    int i = 0;
    for (int u = FU == 3 ? 0 : blockIdx.x; FU == 3 || u < U; u += P, i++) {
        const int slot = i % NSLOT;
        sfp_wait(bar0 + 8 * slot, (i / NSLOT) & 1);
        if (FU && i == 0 && tid == 0) sfftr(2);
        const int* m = s_meta + slot * SFP_META;
        if constexpr (FU == 3) { u = m[3]; if (u < 0 || u >= U) break; }
        const int nc = m[0];
        const float sc_g = __int_as_float(m[1]), sc_u = __int_as_float(m[2]);
        const int ntv = (nc + 7) >> 3;
        const uint32_t base = slot0 + slot * SFP_GU_SLOT;
        // slot row of mt: gate rows rh*16 + g (+8), up rows 32 + rh*16 + g (+8)
        uint32_t ra[4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) ra[mt] = base + ((mt >> 1) * 32 + rh * 16 + g + (mt & 1) * 8) * SFP_GU_RS + kq * 160;
        bool xv[NT];
        const bf16* xp[NT];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            xv[j] = (j * 8 + g) < nc;
            const int p = xv[j] ? m[8 + j * 8 + g] : 0;
            xp[j] = X + (size_t)(p / Q4_TOPK) * Q4_D + kq * 512 + 16 * t;
        }
        uint4 xn[NT][2];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if (xv[j]) { xn[j][0] = sfk_ldx(xp[j]); xn[j][1] = sfk_ldx(xp[j] + 8); }
            else { xn[j][0] = make_uint4(0u, 0u, 0u, 0u); xn[j][1] = xn[j][0]; }
        }
        uint32_t hc[4][2];
        uint2 scw[4];
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
            const uint4 h0 = sfp_ld128(ra[mt] + 128), h1 = sfp_ld128(ra[mt] + 144);
            hc[mt][0] = sfk_hc(h0, h1, 0, sel); hc[mt][1] = sfk_hc(h0, h1, 1, sel);
            const int row = (mt >> 1) * 32 + rh * 16 + g + (mt & 1) * 8;
            scw[mt] = sfp_ld64(base + SFP_GU_CODE + row * 32 + kq * 8);
        }
        float acc[2][NT][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[a][j][c] = 0.f;
#pragma unroll
        for (int s = 0; s < 8; s++) {
            uint4 xb[NT][2];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                xb[j][0] = xn[j][0]; xb[j][1] = xn[j][1];
                if (s + 1 < 8 && xv[j]) { xn[j][0] = sfk_ldx(xp[j] + 64 * (s + 1)); xn[j][1] = sfk_ldx(xp[j] + 64 * (s + 1) + 8); }
            }
            uint32_t L[4], hh[4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++) {
                L[mt] = sfp_ld32(ra[mt] + 16 * s + 4 * t);
                hh[mt] = ((hc[mt][s >> 2] >> (8 * (s & 3))) & 0xffu) << 11;
            }
            float tmp[2][NT][4];
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int j = 0; j < NT; j++)
#pragma unroll
                    for (int c = 0; c < 4; c++) tmp[a][j][c] = 0.f;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint2 lv[4];
#pragma unroll
                for (int mt = 0; mt < 4; mt++) lv[mt] = sfk_lds(L[mt], hh[mt], q, lut);
                uint32_t ga0, ga2, gb0, gb2, ua0, ua2, ub0, ub2;
                sfk_sgn(lv[0], L[0], q, ga0, ga2);
                sfk_sgn(lv[1], L[1], q, gb0, gb2);
                sfk_sgn(lv[2], L[2], q, ua0, ua2);
                sfk_sgn(lv[3], L[3], q, ub0, ub2);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    if (j >= ntv) break;
                    const uint32_t b0 = (q & 2) ? ((q & 1) ? xb[j][1].z : xb[j][1].x) : ((q & 1) ? xb[j][0].z : xb[j][0].x);
                    const uint32_t b1 = (q & 2) ? ((q & 1) ? xb[j][1].w : xb[j][1].y) : ((q & 1) ? xb[j][0].w : xb[j][0].y);
                    sfk_mma(tmp[0][j], ga0, gb0, ga2, gb2, b0, b1);
                    sfk_mma(tmp[1][j], ua0, ub0, ua2, ub2, b0, b1);
                }
            }
            const float sgA = sfk_sc(scw[0], s), sgB = sfk_sc(scw[1], s), suA = sfk_sc(scw[2], s), suB = sfk_sc(scw[3], s);
#pragma unroll
            for (int j = 0; j < NT; j++) {
                acc[0][j][0] = fmaf(tmp[0][j][0], sgA, acc[0][j][0]); acc[0][j][1] = fmaf(tmp[0][j][1], sgA, acc[0][j][1]);
                acc[0][j][2] = fmaf(tmp[0][j][2], sgB, acc[0][j][2]); acc[0][j][3] = fmaf(tmp[0][j][3], sgB, acc[0][j][3]);
                acc[1][j][0] = fmaf(tmp[1][j][0], suA, acc[1][j][0]); acc[1][j][1] = fmaf(tmp[1][j][1], suA, acc[1][j][1]);
                acc[1][j][2] = fmaf(tmp[1][j][2], suB, acc[1][j][2]); acc[1][j][3] = fmaf(tmp[1][j][3], suB, acc[1][j][3]);
            }
        }
        // fixed-order K-quarter reduction through the (now consumed) slot, exactly as tc_sfk_gu
        float (*s_red)[2][NT][16][8] = reinterpret_cast<float (*)[2][NT][16][8]>(sfp_sm + 8192 + slot * SFP_GU_SLOT);
        int rows_tk = 0, ks_tk = 0;
        sfp_cbar(); // every consumer warp is done with the slot's weights
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int j = 0; j < NT; j++) {
                s_red[warp][a][j][g][2 * t] = acc[a][j][0];
                s_red[warp][a][j][g][2 * t + 1] = acc[a][j][1];
                s_red[warp][a][j][g + 8][2 * t] = acc[a][j][2];
                s_red[warp][a][j][g + 8][2 * t + 1] = acc[a][j][3];
            }
        sfp_cbar();
        const int blk = u & 15;
        for (int tk = warp; tk < nc; tk += 8) {
            const int h = lane >> 4, rr = lane & 15, j = tk >> 3, n = tk & 7;
            float vg = s_red[h][0][j][rr][n], vu = s_red[h][1][j][rr][n];
            vg += s_red[2 + h][0][j][rr][n]; vu += s_red[2 + h][1][j][rr][n];
            vg += s_red[4 + h][0][j][rr][n]; vu += s_red[4 + h][1][j][rr][n];
            vg += s_red[6 + h][0][j][rr][n]; vu += s_red[6 + h][1][j][rr][n];
            const int p = m[8 + tk];
            rows_tk = p / Q4_TOPK; ks_tk = p % Q4_TOPK;
            const float gg = warp_bfr(vg * sc_g), uu = warp_bfr(vu * sc_u);
            float v = __bfloat162float(__float2bfloat16_rn(warp_bfr(gg / (1.0f + __expf(-gg))) * uu));
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (o - v) : (v + o);
            }
            eact[(size_t)rows_tk * Q4_ACT_TOT + ks_tk * Q4_MOE_I + blk * 32 + lane] = __float2bfloat16_rn(v * 0.1767766952966369f);
        }
        if constexpr (FU != 0) {
            sfp_cbar(); // all eact rows of this unit stored
            if (tid == 0) { __threadfence(); atomicAdd(done + (u >> 4), 1); }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // generic s_red writes before the async refill
        __syncwarp();
        if (lane == 0) sfp_arrive(bar0 + 8 * (NSLOT + slot));
    }
    if constexpr (FU == 3) st[1] = i;
    if (FU && tid == 0) sfftr(3);
    }
}
// (Tried: the gu producer warming L2 with the first dn units after its last unit: no net change, DRAM bytes just move.)
#define SFP_GU(NT) extern "C" __global__ void __launch_bounds__(288, 1) tc_sfp_gu_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact) { \
    PDL_LAUNCH; sfp_gu_impl<NT, 2>(ep, ent, nexp, prs, X, eact); }
SFP_GU(1) SFP_GU(2) SFP_GU(3) SFP_GU(4)
// opt-dec FERRITE_SFF: gate/up and down in ONE persistent launch. Same units, same instruction sequences, same eact, so
// outputs are bit-identical to sfp_gu + sfp_dn. A down unit of entry ei starts as soon as the 16 gu units of ei are done
// (global per-entry counters), so dn's start-up and gu's uneven tail overlap instead of running back to back.
// done: int[1024] zero-initialised; the last CTA resets it. grid = SM count (all CTAs co-resident), 288 threads.
#define SFF(NT) extern "C" __global__ void __launch_bounds__(288, 1) tc_sff_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact, float* Y, int bfo, int* done) { \
    PDL_LAUNCH; if (threadIdx.x == 0) sfftr(0); \
    sfp_gu_impl<NT, 2, 1>(ep, ent, nexp, prs, X, eact, done); \
    __syncthreads(); \
    { extern __shared__ __align__(128) uint8_t sfp_sm[]; \
      const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(sfp_sm) + 8192 + 2 * SFP_GU_SLOT + 2 * SFP_META * 4; \
      if (threadIdx.x < 4) asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(b0 + 8 * threadIdx.x) : "memory"); } \
    __syncthreads(); \
    sfp_dn_impl<NT, 3, 1, 1>(ep, ent, nexp, prs, eact, Y, bfo, done); }
SFF(1) SFF(2) SFF(3) SFF(4)
// opt-dec2 FERRITE_SFF=2: as tc_sff, but gate/up and down share one 2-slot ring: the producer warp moves from its last
// gate/up unit straight to its first down unit (no __syncthreads / barrier re-init between the phases), and down weights
// are requested before waiting for the entry's eact rows. Same units, same instruction sequences -> bit-identical.
#define SFF2(NT) extern "C" __global__ void __launch_bounds__(288, 1) tc_sff2_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact, float* Y, int bfo, int* done) { \
    PDL_LAUNCH; if (threadIdx.x == 0) sfftr(0); \
    sfp_gu_impl<NT, 2, 2>(ep, ent, nexp, prs, X, eact, done); \
    const int U = *nexp * 16, b = blockIdx.x, P = gridDim.x; \
    sfp_dn_impl<NT, 2, 1, 2>(ep, ent, nexp, prs, eact, Y, bfo, done, b < U ? (U - 1 - b) / P + 1 : 0); }
SFF2(1) SFF2(2) SFF2(3) SFF2(4)
// opt-dec2 FERRITE_SFF=3: tc_sff2 + dynamic unit schedule (each producer draws its next unit from a global counter; gate/up
// units first, then down units, so big units go first and small ones fill the tail). Unit math unchanged -> bit-identical.
#define SFF3(NT) extern "C" __global__ void __launch_bounds__(288, 1) tc_sff3_nt##NT( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, bf16* eact, float* Y, int bfo, int* done) { \
    PDL_LAUNCH; if (threadIdx.x == 0) sfftr(0); \
    int st[2] = {0, 0}; \
    sfp_gu_impl<NT, 2, 3>(ep, ent, nexp, prs, X, eact, done, st); \
    sfp_dn_impl<NT, 2, 1, 3>(ep, ent, nexp, prs, eact, Y, bfo, done, st[1], st[0]); }
SFF3(1) SFF3(2) SFF3(3) SFF3(4)

// ============================================================================================================
// PMQ (FERRITE_PMOE_P=1): pipelined SF4D64 prefill experts (M > 31), drop-in for tc_pmoe_sf4d6_g{0,1} (same grid, same
// entries) and bit-identical to them; gate/up additionally fused with the routed SwiGLU + H_32 (tc_pmq_sf4d6_g1_sw).
// Why: tc_pmoe_sf4d6 ran at ~36-41 TFLOPS (30-34 % of the 121 TFLOPS bf16 mma.sync peak measured with mma-peak): every
// 64-k step began with dependent global loads of that step's weight words/scales, X was staged one step ahead with two
// CTA barriers per step, a weight quad cost two shuffles + 4 int->float + 4 fp32 multiplies + packs, and a branch +
// convergence barrier guarded every mma for the live token-tile count.
// Here: (1) weights (w_lo 16 B + w_hi 4 B per row per step, group scales 8 B per row per stripe) and X share a 3-stage
// cp.async ring with one barrier per step; (2) a weight quad decodes with the SFK bank-replicated SMEM LUT + one integer
// multiply-xor for the signs + one bf16x2 multiply by the group scale (exact magnitude x exact e4m3 scale, rounded once
// to bf16 = the same bf16 the fp32 path produced); (3) the K loop is instantiated per live tile count; (4) q-major mma
// order with one 16 B B-load per two k16 slices. The mma sequence (operands, k order, accumulation order) is unchanged.
// Measured on the side (microbench, real routing ids, M = 2048): register double-buffered weights (8 steps ahead) instead
// of the ring: same speed, 60 more registers; 128-token tiles (chunk 128, 1 CTA/SM): 30 % slower; no-memory/no-barrier
// probes: the skeleton itself tops out at ~60-70 useful TFLOPS, so per-step issue (decode + staging) is the limiter.
// ============================================================================================================
__device__ __forceinline__ uint32_t pmp_mul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// Same math as sfk_lds + sfk_sgn + group-scale multiply, but plain C++ (not volatile asm) so the compiler may schedule it
// freely around the mma. lutb = this lane's replica (generic pointer into the SMEM table).
__device__ __forceinline__ void pmp_dec(uint32_t L, uint32_t hh, int q, const uint8_t* lutb, uint32_t sc2, uint32_t& lo, uint32_t& hi) {
    const uint32_t idx = ((L >> (9 + 4 * q)) & 0x780u) | ((hh >> (2 * q)) & 0x1800u);
    const uint2 v = *reinterpret_cast<const uint2*>(lutb + idx);
    const uint32_t x = (L >> (4 * q)) & 15u;
    lo = pmp_mul2(v.x ^ ((x * 0x40008000u) & 0x80008000u), sc2);
    hi = pmp_mul2(v.y ^ ((x * 0x10002000u) & 0x80008000u), sc2);
}

constexpr int PMQ_NS = 3;
#ifndef PMQ_QP
#define PMQ_QP 1
#endif
// SW = 1 (gate/up only): the CTA owns gate rows r0..r0+63 (warps 0-3) and the matching up rows (warps 4-7), and the epilogue
// does SwiGLU + the H_32 rotation + the 1/sqrt(32) scale exactly as moe_swiglu_h32_b would on the bf16 gate/up values, writing
// the rotated eact for the down kernel directly: the 2 x bf16 gate/up round trip and the separate routed SwiGLU launch go away.
template <int GU, int SW, int CT = 8>
__device__ __forceinline__ void pmq_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    static_assert(!SW || GU, "fused SwiGLU is a gate/up epilogue");
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int TOK = CT * 8, BR = 128; // CT = 16: 128-token tiles (X ring in dynamic SMEM, 2 CTAs/SM by registers)
    constexpr int K = GU ? Q4_D : Q4_MOE_I;
    constexpr int NSTR = K / 512, NSTEPS = NSTR * 8;
    constexpr size_t ROW_B = (size_t)NSTR * 160;
    __shared__ __align__(16) uint32_t s_lut[2048];
    __shared__ int srow[TOK];
    __shared__ __align__(16) bf16 sXs[CT == 8 ? PMQ_NS : 1][CT == 8 ? TOK : 1][72];
    extern __shared__ __align__(16) uint8_t pmq_dyn[];
    bf16 (*sX)[TOK][72] = CT == 8 ? reinterpret_cast<bf16 (*)[TOK][72]>(&sXs[0][0][0]) : reinterpret_cast<bf16 (*)[TOK][72]>(pmq_dyn);
    __shared__ __align__(16) uint32_t sWlo[PMQ_NS][BR][4];
    __shared__ __align__(16) uint32_t sWhi[PMQ_NS][BR];
    __shared__ __align__(16) uint8_t sSc[2][BR][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int nb0 = blockIdx.x * BR, n0 = nb0 + warp * 16;
    const ExpPtr* E = ep + e;
    const uint8_t* wrow; const uint8_t* srow_sc; float ws2;
    if (SW) { // staging row tid & 127: < 64 gate row r0 + i, else up row r0 + i - 64; warps 0-3 gate, 4-7 up
        const int r0 = blockIdx.x * 64, i = tid & 127, r = r0 + (i & 63);
        wrow = ((i < 64) ? E->gc : E->uc) + (size_t)r * ROW_B;
        srow_sc = ((i < 64) ? E->gs : E->us) + (size_t)r * (K >> 6);
        ws2 = warp < 4 ? E->wg : E->wu;
    } else {
        const uint8_t *W, *Ws;
        if (GU) { if (nb0 < Q4_MOE_I) { W = E->gc; Ws = E->gs; ws2 = E->wg; } else { W = E->uc; Ws = E->us; ws2 = E->wu; } }
        else { W = E->dc; Ws = E->ds; ws2 = E->wd; }
        const int row_base = GU ? (nb0 % Q4_MOE_I) : nb0;
        wrow = W + (size_t)(row_base + (tid & 127)) * ROW_B; // row this thread stages
        srow_sc = Ws + (size_t)(row_base + (tid & 127)) * (K >> 6);
    }
    sfk_load_lut(s_lut, tid, 256);
    const uint8_t* lutb = reinterpret_cast<const uint8_t*>(s_lut) + 8 * (lane & 15);
    const int rA = warp * 16 + g, rB = rA + 8;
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
        auto stage = [&](int step, int buf) {
            const int kb = step * 64, st = step >> 3, s64 = step & 7;
#pragma unroll
            for (int rep = 0; rep < CT / 4; rep++) {
                const int idx = tid + rep * 256;
                const int tok = idx >> 3, ch = idx & 7, o = srow[tok];
                cp16(&sX[buf][tok][ch * 8], X + (o >= 0 ? (size_t)o : 0) + kb + ch * 8, tok < ntile * 8 && o >= 0);
            }
            if (tid < 128) cp16(&sWlo[buf][tid][0], wrow + st * 160 + 16 * s64, true);
            else cp4(&sWhi[buf][tid - 128], wrow + st * 160 + 128 + 4 * s64);
            if (s64 == 0 && tid < 128) cp8(&sSc[st & 1][tid][0], srow_sc + 8 * st);
            cp_commit();
        };
#pragma unroll
        for (int s0 = 0; s0 < PMQ_NS - 1; s0++) stage(s0, s0);
        // The K loop is instantiated per live token-tile count (warp-uniform): no per-tile branch + convergence barrier
        // around each mma (those were ~20 % of the issued instructions).
        auto kloop = [&](auto ntc) {
            constexpr int NTL = decltype(ntc)::value;
#pragma unroll 1
            for (int step = 0; step < NSTEPS; step++) {
                cp_wait<PMQ_NS - 2>();
                __syncthreads();
                { const int ns = step + PMQ_NS - 1; if (ns < NSTEPS) stage(ns, ns % PMQ_NS); else cp_commit(); }
                const int buf = step % PMQ_NS, s64 = step & 7, sp = (step >> 3) & 1;
                const uint32_t LA = sWlo[buf][rA][t], LB = sWlo[buf][rB][t];
                const uint32_t hA = ((sWhi[buf][rA] >> (8 * t)) & 0xffu) << 11, hB = ((sWhi[buf][rB] >> (8 * t)) & 0xffu) << 11;
                const uint32_t bsA = e4m3_pos_bf(sSc[sp][rA][s64] & 0x7fu), bsB = e4m3_pos_bf(sSc[sp][rB][s64] & 0x7fu);
                const uint32_t scA2 = bsA | (bsA << 16), scB2 = bsB | (bsB << 16);
                uint32_t ua[4][4];
                constexpr bool QP = PMQ_QP && CT == 8; // 16 B B-loads need 4 regs per tile: only for 8 tiles
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    pmp_dec(LA, hA, q, lutb, scA2, ua[q][0], ua[q][2]);
                    pmp_dec(LB, hB, q, lutb, scB2, ua[q][1], ua[q][3]);
                }
#pragma unroll
                for (int qp = 0; qp < 2; qp++) { // one 16 B B-load covers two k16 slices; consecutive mma hit different tiles
                    uint4 xq[NTL];
#pragma unroll
                    for (int c = 0; c < NTL; c++) if (QP) xq[c] = *reinterpret_cast<const uint4*>(&sX[buf][c * 8 + g][t * 16 + qp * 8]);
#pragma unroll
                    for (int qq = 0; qq < 2; qq++) {
                        const int q = qp * 2 + qq;
#pragma unroll
                        for (int c = 0; c < NTL; c++) {
                            uint32_t b0, b1;
                            if (QP) { b0 = qq ? xq[c].z : xq[c].x; b1 = qq ? xq[c].w : xq[c].y; }
                            else { const uint2 x2 = *reinterpret_cast<const uint2*>(&sX[buf][c * 8 + g][t * 16 + q * 4]); b0 = x2.x; b1 = x2.y; }
                            mma16816(acc[c], ua[q][0], ua[q][1], ua[q][2], ua[q][3], b0, b1);
                        }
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
        if constexpr (SW) {
            // gate/up as the unfused path stores them (bf16 of acc * ws2) -> SMEM [64 tok][128 rows], then SwiGLU + H_32
            bf16 (*sE)[136] = reinterpret_cast<bf16 (*)[136]>(&sX[0][0][0]);
            static_assert(PMQ_NS * TOK * 72 >= TOK * 136, "eact staging must fit the X ring");
            __syncthreads(); // all warps are done with the ring
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int j2 = 0; j2 < 2; j2++) {
                    const int jt = c * 8 + 2 * t + j2;
                    sE[jt][warp * 16 + g] = __float2bfloat16_rn(acc[c][j2] * ws2);
                    sE[jt][warp * 16 + g + 8] = __float2bfloat16_rn(acc[c][2 + j2] * ws2);
                }
            __syncthreads();
            bf16* eact = reinterpret_cast<bf16*>(Y);
            const int nv = min(TOK, cnt - c0);
            for (int pi = warp; pi < nv * 2; pi += 8) {
                const int jt = pi >> 1, cb = pi & 1, c = cb * 32 + lane;
                const float gg = __bfloat162float(sE[jt][c]), uu = __bfloat162float(sE[jt][64 + c]);
                float v = __bfloat162float(__float2bfloat16_rn(warp_bfr(gg / (1.0f + expf(-gg))) * uu));
#pragma unroll
                for (int mask = 1; mask < 32; mask <<= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = (lane & mask) ? (o - v) : (v + o);
                }
                const int p = prs[start + c0 + jt];
                eact[(size_t)(p / Q4_TOPK) * Q4_ACT_TOT + (p % Q4_TOPK) * Q4_MOE_I + blockIdx.x * 64 + c] = __float2bfloat16_rn(v * 0.1767766952966369f);
            }
        } else {
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j < cnt) {
                    const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                    const size_t yb = GU ? (size_t)row * Q4_GU_TOT + 2 * k * Q4_MOE_I + n0 : ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                    ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
                }
            }
        }
        }
    }
}
#define PMQ_SF(GU, SW, CT, SUF) extern "C" __global__ void __launch_bounds__(256, 2) tc_pmq_sf4d6_g##GU##SUF( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY pmq_impl<GU, SW, CT>(ep, ent, nexp, prs, X, Y, bfo); }
// (CT = 16, 128-token tiles with chunk 128 entries, needs PMQ_NS * 128 * 72 * 2 B of dynamic SMEM and runs 1 CTA/SM:
// measured 30 % slower than CT = 8 at M = 4096, not instantiated.)
PMQ_SF(1, 0, 8, ) PMQ_SF(0, 0, 8, ) PMQ_SF(1, 1, 8, _sw)

// PMQ down with NRB 128-row blocks per CTA: the ring runs straight through the blocks, so the per-CTA start-up (LUT,
// token list, first stages) is paid once per NRB blocks and the next block's first stages load under the current one.
template <int NRB>
__device__ __forceinline__ void pmq_dn_impl(const ExpPtr* __restrict__ ep, const int* __restrict__ ent, const int* __restrict__ nexp,
        const int* __restrict__ prs, const bf16* __restrict__ X, float* __restrict__ Y, int bfo) {
    if ((int)blockIdx.y >= *nexp) return;
    constexpr int TOK = 64, CT = 8, BR = 128, NSTEPS = NRB * 8;
    __shared__ __align__(16) uint32_t s_lut[2048];
    __shared__ int srow[TOK];
    __shared__ __align__(16) bf16 sX[PMQ_NS][TOK][72];
    __shared__ __align__(16) uint32_t sWlo[PMQ_NS][BR][4];
    __shared__ __align__(16) uint32_t sWhi[PMQ_NS][BR];
    __shared__ __align__(16) uint8_t sSc[2][BR][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const ExpPtr* E = ep + e;
    const float ws2 = E->wd;
    const int rb0 = blockIdx.x * NRB;
    const uint8_t* wrow0 = E->dc + (size_t)(rb0 * BR + (tid & 127)) * 160;
    const uint8_t* srow_sc0 = E->ds + (size_t)(rb0 * BR + (tid & 127)) * 8;
    sfk_load_lut(s_lut, tid, 256);
    const uint8_t* lutb = reinterpret_cast<const uint8_t*>(s_lut) + 8 * (lane & 15);
    const int rA = warp * 16 + g, rB = rA + 8;
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) {
            const int j = c0 + tid;
            if (j < cnt) { const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK; srow[tid] = row * Q4_ACT_TOT + k * Q4_MOE_I; }
            else srow[tid] = -1;
        }
        __syncthreads();
        const int ntile = min(CT, (cnt - c0 + 7) / 8);
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
        auto stage = [&](int step, int buf) {
            const int rb = step >> 3, s64 = step & 7;
#pragma unroll
            for (int rep = 0; rep < 2; rep++) {
                const int idx = tid + rep * 256;
                const int tok = idx >> 3, ch = idx & 7, o = srow[tok];
                cp16(&sX[buf][tok][ch * 8], X + (o >= 0 ? (size_t)o : 0) + s64 * 64 + ch * 8, tok < ntile * 8 && o >= 0);
            }
            const uint8_t* wr = wrow0 + (size_t)rb * BR * 160;
            if (tid < 128) cp16(&sWlo[buf][tid][0], wr + 16 * s64, true);
            else cp4(&sWhi[buf][tid - 128], wr + 128 + 4 * s64);
            if (s64 == 0 && tid < 128) cp8(&sSc[rb & 1][tid][0], srow_sc0 + (size_t)rb * BR * 8);
            cp_commit();
        };
#pragma unroll
        for (int s0 = 0; s0 < PMQ_NS - 1; s0++) stage(s0, s0);
        auto kloop = [&](auto ntc) { // instantiated per live token-tile count, as in pmq_impl
            constexpr int NTL = decltype(ntc)::value;
#pragma unroll 1
        for (int step = 0; step < NSTEPS; step++) {
            cp_wait<PMQ_NS - 2>();
            __syncthreads();
            { const int ns = step + PMQ_NS - 1; if (ns < NSTEPS) stage(ns, ns % PMQ_NS); else cp_commit(); }
            const int buf = step % PMQ_NS, s64 = step & 7, rb = step >> 3, sp = rb & 1;
            const uint32_t LA = sWlo[buf][rA][t], LB = sWlo[buf][rB][t];
            const uint32_t hA = ((sWhi[buf][rA] >> (8 * t)) & 0xffu) << 11, hB = ((sWhi[buf][rB] >> (8 * t)) & 0xffu) << 11;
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
                    for (int c = 0; c < NTL; c++) {
                        mma16816(acc[c], ua[q][0], ua[q][1], ua[q][2], ua[q][3], qq ? xq[c].z : xq[c].x, qq ? xq[c].w : xq[c].y);
                    }
                }
            }
            if (s64 == 7) { // block rb done: store and restart the accumulators
                const int n0 = (rb0 + rb) * BR + warp * 16;
#pragma unroll
                for (int c = 0; c < CT; c++) {
#pragma unroll
                    for (int j2 = 0; j2 < 2; j2++) {
                        const int j = c0 + c * 8 + 2 * t + j2;
                        if (j < cnt) {
                            const int p = prs[start + j], row = p / Q4_TOPK, k = p % Q4_TOPK;
                            const size_t yb = ((size_t)row * (bfo ? Q4_TOPK : Q4_NSLOTS) + k) * Q4_D + n0;
                            ysto(Y, yb + g, acc[c][j2] * ws2, bfo); ysto(Y, yb + g + 8, acc[c][2 + j2] * ws2, bfo);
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
    }
}
#define PMQ_DN(NRB) extern "C" __global__ void __launch_bounds__(256, 2) tc_pmq_dn_r##NRB( \
        const ExpPtr* ep, const int* ent, const int* nexp, const int* prs, const bf16* X, float* Y, int bfo) { \
    PDL_ENTRY pmq_dn_impl<NRB>(ep, ent, nexp, prs, X, Y, bfo); }
PMQ_DN(4) // (NRB 2/8/16 measured: 40.2 / 41.5 / 37.0 TFLOPS vs 41.4 for 4 at M = 2048)

// ============================================================================================================
// FERRITE_UPMIX4 (opt-pre 2026-12-14): persistent HC up + gate + mix. Same operands, mma chain and epilogue arithmetic as
// tc_mxf8_upmix_x3 (bit-identical), but each CTA keeps one 128-row x K=256 weight tile resident in shared memory and walks
// a contiguous run of (weight tile, 64-token tile) work items: the next token tile's Xq/Xs are prefetched during the
// mma of the current one and the h slab of the next tile during the epilogue, so the L2 latency is no longer paid per
// 64-K stage (x3: 1024 short CTAs per 1024 rows, 4 dependent load rounds each). grid (n_cta) x 256, smem 93440 B.
// ============================================================================================================
#define UX4_WS 272
#define UX4_SMEM (128 * UX4_WS + 128 * 8 + 256 + 2 * (64 * UX4_WS + 64 * 8) + 64 * 4 * 32 * 2 + 64 * 4 * 4 + 64 * 32 * 2)
extern "C" __global__ void __launch_bounds__(256, 1) tc_mxf8_upmix_x4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
        const uint8_t* __restrict__ Xq_g, const uint8_t* __restrict__ Xs_g, int M,
        const bf16* __restrict__ hsrc, const float* __restrict__ rinv, const bf16* __restrict__ nw,
        bf16* __restrict__ mixed) {
    PDL_LAUNCH; extern __shared__ __align__(16) uint8_t sm[];
    constexpr int K = Q4_HCR, N = Q4_SD, CT = 8, NTN = N / 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int rA = warp * 16 + g, rB = rA + 8;
    uint8_t* Wsm = sm;                                   // [128][272]
    uint8_t* Wss = Wsm + 128 * UX4_WS;                   // [128][8]
    bf16* wsm = reinterpret_cast<bf16*>(Wss + 128 * 8);  // [4 s][32 d]
    uint8_t* xb0 = reinterpret_cast<uint8_t*>(wsm + 128);
    constexpr int XB = 64 * UX4_WS + 64 * 8;             // Xq [64][272] + Xs [64][8]
    bf16* nsm = reinterpret_cast<bf16*>(xb0 + 2 * XB);   // [64 tok][4 s][32 d]
    float* rsm = reinterpret_cast<float*>(nsm + 64 * 4 * 32);  // [64][4]
    bf16* osm = reinterpret_cast<bf16*>(rsm + 64 * 4);   // [64][32]
    const int ntt = (M + 63) / 64, items = NTN * ntt;
    const int i0 = (int)(((long long)blockIdx.x * items) / gridDim.x), i1 = (int)(((long long)(blockIdx.x + 1) * items) / gridDim.x);
    if (i0 >= i1) { PDL_WAIT; return; }
    auto load_w = [&](int nt) {
        const int nb0 = nt * 128;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + j * 256, r = i >> 4, ch = i & 15;
            cp16(Wsm + r * UX4_WS + ch * 16, W + (size_t)(nb0 + r) * K + ch * 16, true);
        }
        if (tid < 64) cp16(Wss + tid * 16, Ws + (size_t)nb0 * (K >> 5) + tid * 16, true);
        if (tid < 16) { const int s = tid >> 2, pc = tid & 3; cp16(wsm + s * 32 + pc * 8, nw + s * Q4_D + (nb0 >> 2) + pc * 8, true); }
    };
    auto load_x = [&](int tt, int b) {
        uint8_t* xq = xb0 + b * XB; uint8_t* xs = xq + 64 * UX4_WS;
        const int m0 = tt * 64;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * 256, tok = i >> 4, ch = i & 15, m = m0 + tok;
            cp16(xq + tok * UX4_WS + ch * 16, Xq_g + (size_t)(m < M ? m : 0) * K + ch * 16, m < M);
        }
        if (tid < 64) { const int m = m0 + tid; cp8(xs + tid * 8, Xs_g + (size_t)(m < M ? m : 0) * 8); }
    };
    auto load_h = [&](int nt, int tt) {
        const int d0 = (nt * 128) >> 2, m0 = tt * 64;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int id = tid + i * 256, tok = id >> 4, s = (id >> 2) & 3, pc = id & 3;
            const int m = m0 + tok;
            cp16(nsm + (tok * 4 + s) * 32 + pc * 8, hsrc + (size_t)(m < M ? m : 0) * Q4_SD + s * Q4_D + d0 + pc * 8, m < M);
        }
        if (tid < 64) { const int m = m0 + tid; cp16(rsm + tid * 4, rinv + (size_t)(m < M ? m : 0) * 4, m < M); }
    };
    int nt = i0 / ntt, tt = i0 % ntt;
    load_w(nt);
    cp_commit();
    PDL_WAIT;
    load_x(tt, 0);
    cp_commit();
    load_h(nt, tt);
    cp_commit();
#pragma unroll 1
    for (int i = i0, k = 0; i < i1; i++, k++) {
        const int nb0 = nt * 128, m0 = tt * 64;
        const int ni = i + 1, nnt = ni / ntt, ntt_ = ni % ntt;
        cp_wait<1>();
        __syncthreads();
        if (ni < i1) load_x(ntt_, (k + 1) & 1);
        cp_commit();
        const uint8_t* Xq = xb0 + (k & 1) * XB;
        const uint8_t* Xs = Xq + 64 * UX4_WS;
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
#pragma unroll
        for (int it = 0; it < K / 64; it++) {
            uint32_t sfa = 0u;
            if (t < 2) { const uint8_t* p = Wss + (t == 0 ? rA : rB) * 8 + 2 * it; sfa = (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
            uint32_t sfb[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) {
                sfb[c] = 0u;
                if (t == 0) {
                    const int lm = c * 8 + g;
                    const uint8_t* p = Xs + lm * 8 + 2 * it;
                    sfb[c] = (m0 + lm < M) ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | 0x7f7f0000u) : 0x7f7f7f7fu;
                }
            }
#pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                const int kb = it * 64 + sub * 32;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Wsm + rA * UX4_WS + kb + 4 * t);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Wsm + rB * UX4_WS + kb + 4 * t);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Wsm + rA * UX4_WS + kb + 16 + 4 * t);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Wsm + rB * UX4_WS + kb + 16 + 4 * t);
#pragma unroll
                for (int c = 0; c < CT; c++) {
                    const uint8_t* xr = Xq + (c * 8 + g) * UX4_WS + kb;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xr + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t);
                    if (sub == 0) mma_mxf8<0>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                    else mma_mxf8<1>(acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
                }
            }
        }
        cp_wait<1>();
        __syncthreads();
        const int n0 = nb0 + warp * 16;
        const int s_ = g & 3, q = g >> 2;
#pragma unroll
        for (int c = 0; c < CT; c++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int dl = warp * 4 + q + 2 * h;
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int lm = c * 8 + 2 * t + j, m = m0 + lm;
                    float term = 0.f;
                    if (m < M && n0 < N) {
                        const float u = __bfloat162float(__float2bfloat16_rn(acc[c][2 * h + j]));
                        const float sg = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-u))));
                        const float hf = __bfloat162float(nsm[(lm * 4 + s_) * 32 + dl]);
                        const float nf = __bfloat162float(__float2bfloat16_rn(hf * rsm[lm * 4 + s_] * (1.0f + __bfloat162float(wsm[s_ * 32 + dl]))));
                        term = __bfloat162float(__float2bfloat16_rn(sg * nf));
                    }
                    const int base = (lane & ~12);
                    const float t0 = __shfl_sync(0xffffffffu, term, base), t1 = __shfl_sync(0xffffffffu, term, base + 4);
                    const float t2 = __shfl_sync(0xffffffffu, term, base + 8), t3 = __shfl_sync(0xffffffffu, term, base + 12);
                    if (s_ == 0 && m < M && n0 < N) {
                        float a = 0.f; a += t0; a += t1; a += t2; a += t3;
                        osm[lm * 32 + dl] = __float2bfloat16_rn(a / 4.0f);
                    }
                }
            }
        }
        __syncthreads();
        {
            const int tok = tid >> 2, pc = tid & 3, om = m0 + tok;
            if (om < M) *reinterpret_cast<uint4*>(mixed + (size_t)om * Q4_D + (nb0 >> 2) + pc * 8) = *reinterpret_cast<const uint4*>(osm + tok * 32 + pc * 8);
        }
        __syncthreads();
        if (ni < i1) {
            if (nnt != nt) { cp_wait<0>(); load_w(nnt); cp_commit(); }
            load_h(nnt, ntt_);
        }
        cp_commit();
        nt = nnt; tt = ntt_;
    }
    cp_wait<0>();
}
#include "pfx.cuh"
