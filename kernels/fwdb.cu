// ferrite-qwen4: BATCHED forward kernels for Qwen4-35B-A3B (D=2048, S=4, SD=8192, HC_R=256,
// GDN 16K/32V x 128, QSA 16Q/2KV x 256, MoE 256 experts top-8 I=512 + shared I=512, PLE 128x1250028 FP8).
// Row metadata: rpos[M], rslot[M]; segments seg[3*nseg] = (row_begin, row_end, slot).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "pdl.h"

#define D 2048
#define S 4
#define SD 8192
#define HC_R 256
#define HC_DN 260
#define GDN_NV 32
#define GDN_VPK 2
#define GDN_VDIM 4096
#define GDN_BA 64
#define ATTN_NQ 16
#define ATTN_QPKV 8
#define ATTN_QG 8192
#define ATTN_QOUT 4096
#define MOE_NE 256
#define MOE_TOPK 8
#define MOE_NSLOTS 9
#define MOE_I 512
#define MOE_GU_TOT 8192
#define MOE_ACT_TOT 4096
#define MOE_SWIGLU_TOT 4608
#define PLE_HD 128
#define PLE_SHARD_ROWS 1250028
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float block_sum(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    if (w == 0) { t = l < nw ? red[l] : 0.f; for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o); if (l == 0) red[0] = t; }
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (w == 0) { float t = l < nw ? red[l] : -INFINITY; for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o)); if (l == 0) red[0] = t; }
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

// ---------------- multi-row GEMVs (fallback / reference) ----------------
template <int MT>
__device__ __forceinline__ void bf16_gemm_impl(const bf16* __restrict__ W, const bf16* __restrict__ X, int ldx, float* __restrict__ Y, int ldy, int N, int K, int M) {
    extern __shared__ bf16 xsb[];
    const int m0 = blockIdx.y * MT, mt = min(MT, M - m0);
    const int kc = K / gridDim.z, k0 = blockIdx.z * kc;
    for (int i = threadIdx.x; i < mt * kc; i += blockDim.x) xsb[i] = X[(size_t)(m0 + i / kc) * ldx + k0 + i % kc];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane & 7, row = (blockIdx.x * 8 + warp) * 4 + (lane >> 3);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; m++) acc[m] = 0.f;
    if (row < N) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K + k0);
        for (int c = g; c < kc / 8; c += 8) {
            uint4 w = __ldg(wr + c);
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int m = 0; m < MT; m++) {
                if (m < mt) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(xsb + m * kc + c * 8);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[m] = fmaf(__uint_as_float(ws[j] << 16), __uint_as_float(xw[j] << 16), acc[m]);
                        acc[m] = fmaf(__uint_as_float(ws[j] & 0xffff0000u), __uint_as_float(xw[j] & 0xffff0000u), acc[m]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; m++)
        for (int o = 4; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
    if (row < N && g == 0)
#pragma unroll
        for (int m = 0; m < MT; m++) if (m < mt) { if (gridDim.z == 1) Y[(size_t)(m0 + m) * ldy + row] = acc[m]; else Y[((size_t)blockIdx.z * M + m0 + m) * N + row] = acc[m]; }
}
#define BF16G(MT) extern "C" __global__ void __launch_bounds__(256) bf16_gemm_m##MT(const bf16* W, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { PDL_ENTRY  bf16_gemm_impl<MT>(W, X, ldx, Y, ldy, N, K, M); }
BF16G(1) BF16G(2) BF16G(4) BF16G(8) BF16G(16)

__device__ __forceinline__ uint4 ldg_stream16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t ldg_stream2(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float e4m3f(uint32_t b) { __nv_fp8_e4m3 v; v.__x = (__nv_fp8_storage_t)b; return float(v); }
__device__ __forceinline__ float e2m1f(uint32_t q) {
    const uint32_t mag = q & 7u;
    uint32_t bits = (mag < 2u) ? (mag ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(bits | ((q & 8u) << 28));
}
template <int MT>
__device__ __forceinline__ void fp4_gemm_impl(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Ws, float ws2, const bf16* __restrict__ X, int ldx,
                                              float* __restrict__ Y, int ldy, int N, int K, int M) {
    extern __shared__ bf16 xsb[];
    const int m0 = blockIdx.y * MT, mt = min(MT, M - m0);
    const int kc = K / gridDim.z, k0 = blockIdx.z * kc;
    for (int i = threadIdx.x; i < mt * kc; i += blockDim.x) xsb[i] = X[(size_t)(m0 + i / kc) * ldx + k0 + i % kc];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane & 7, row = (blockIdx.x * 8 + warp) * 4 + (lane >> 3);
    const int chunks = kc >> 5;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; m++) acc[m] = 0.f;
    if (row < N) {
        const uint8_t* wr = Wq + (size_t)row * (K >> 1) + (k0 >> 1);
        const uint8_t* sr = Ws + (size_t)row * (K >> 4) + (k0 >> 4);
        for (int c = g; c < chunks; c += 8) {
            uint4 w = ldg_stream16(wr + c * 16);
            uint32_t s = ldg_stream2(sr + c * 2);
            float s0 = e4m3f(s & 0xff), s1 = e4m3f(s >> 8);
            float wf[32];
            const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int i = 0; i < 8; i++) wf[q * 8 + i] = e2m1f((wv[q] >> (4 * i)) & 15u);
#pragma unroll
            for (int m = 0; m < MT; m++) {
                if (m < mt) {
                    const bf16* xp = xsb + m * kc + c * 32;
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; i++) { d0 = fmaf(wf[i], ld(xp + i), d0); d1 = fmaf(wf[8 + i], ld(xp + 8 + i), d1); d2 = fmaf(wf[16 + i], ld(xp + 16 + i), d2); d3 = fmaf(wf[24 + i], ld(xp + 24 + i), d3); }
                    acc[m] = fmaf(s0, d0 + d1, fmaf(s1, d2 + d3, acc[m]));
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
    if (row < N && g == 0)
#pragma unroll
        for (int m = 0; m < MT; m++) if (m < mt) { if (gridDim.z == 1) Y[(size_t)(m0 + m) * ldy + row] = acc[m] * ws2; else Y[((size_t)blockIdx.z * M + m0 + m) * N + row] = acc[m]; }
}
#define FP4G(MT) extern "C" __global__ void __launch_bounds__(256) fp4_gemm_m##MT(const uint8_t* Wq, const uint8_t* Ws, float ws2, const bf16* X, int ldx, float* Y, int ldy, int N, int K, int M) { PDL_ENTRY  fp4_gemm_impl<MT>(Wq, Ws, ws2, X, ldx, Y, ldy, N, K, M); }
FP4G(1) FP4G(2) FP4G(4) FP4G(8) FP4G(16)

// ---------------- per-row elementwise ops (blockIdx.y = row) ----------------
extern "C" __global__ void embed_b(const bf16* __restrict__ E, const int* __restrict__ ids, bf16* __restrict__ h) { PDL_ENTRY 
    const int r = blockIdx.y; const size_t id = ids[r];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < SD; i += gridDim.x * blockDim.x) h[(size_t)r * SD + i] = E[id * D + (i % D)];
}
extern "C" __global__ void to_bf16_b(const float* __restrict__ x, bf16* __restrict__ y, int n) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}
// grid (S, M) x 1024
extern "C" __global__ void hc_norm_b(const bf16* __restrict__ h, const bf16* __restrict__ w, bf16* __restrict__ normed) { PDL_ENTRY 
    const int s = blockIdx.x; const size_t ro = (size_t)blockIdx.y * SD;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float v = ld(h + ro + s * D + d); ss += v * v; }
    ss = block_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / D + 1e-6f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int e = s * D + d;
        normed[ro + e] = __float2bfloat16_rn(ld(h + ro + e) * rinv * (1.0f + ld(w + e)));
    }
}
// hc.inject: W [4][SD] bf16, X [M][SD] bf16 -> dn[r * HC_DN + HC_R + 0..3] f32. grid M x 256
extern "C" __global__ void __launch_bounds__(256) hc_inject_b(const bf16* __restrict__ W, const bf16* __restrict__ X, float* __restrict__ dn) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const uint4* X4 = reinterpret_cast<const uint4*>(X + (size_t)r * SD);
    const uint4* W0 = reinterpret_cast<const uint4*>(W);
    const uint4* W1 = reinterpret_cast<const uint4*>(W + SD);
    const uint4* W2 = reinterpret_cast<const uint4*>(W + 2 * SD);
    const uint4* W3 = reinterpret_cast<const uint4*>(W + 3 * SD);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 4
    for (int k = tid; k < SD / 8; k += 256) {
        uint4 xv = X4[k];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 w0 = W0[k], w1 = W1[k], w2 = W2[k], w3 = W3[k];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&w3);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 xf = __bfloat1622float2(xp[i]);
            float2 f0 = __bfloat1622float2(p0[i]);
            float2 f1 = __bfloat1622float2(p1[i]);
            float2 f2 = __bfloat1622float2(p2[i]);
            float2 f3 = __bfloat1622float2(p3[i]);
            a0 = fmaf(xf.x, f0.x, fmaf(xf.y, f0.y, a0));
            a1 = fmaf(xf.x, f1.x, fmaf(xf.y, f1.y, a1));
            a2 = fmaf(xf.x, f2.x, fmaf(xf.y, f2.y, a2));
            a3 = fmaf(xf.x, f3.x, fmaf(xf.y, f3.y, a3));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    __shared__ float sm[4][8];
    const int w = tid >> 5, l = tid & 31;
    if (l == 0) { sm[0][w] = a0; sm[1][w] = a1; sm[2][w] = a2; sm[3][w] = a3; }
    __syncthreads();
    if (tid < 4) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) s += sm[tid][j];
        dn[(size_t)r * HC_DN + HC_R + tid] = s;
    }
}
// dn [M][260], act [M][256], inj [M][4] (null: no inject rows). grid M x 256
extern "C" __global__ void hc_act_b(const float* __restrict__ dn, bf16* __restrict__ act, float* __restrict__ inj) { PDL_ENTRY 
    const int i = threadIdx.x, r = blockIdx.x;
    dn += r * HC_DN;
    if (i < HC_R) { float v = bfr(bfr(dn[i]) / 4.0f); act[r * HC_R + i] = __float2bfloat16_rn(v / (1.0f + expf(-v))); }
    if (inj && i < 4) { float v = bfr(bfr(dn[HC_R + i]) / 4.0f); inj[r * 4 + i] = bfr(2.0f * bfr(sigm(v))); }
}
// Fused hc_act + MXFP8 quantization (1 exact warp per 32-elem group!): eliminates 64x redundant quant32 in upmix! grid (M) x 256
extern "C" __global__ void __launch_bounds__(256) hc_act_mx8_b(const float* __restrict__ dn, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) { PDL_ENTRY
    const int i = threadIdx.x, r = blockIdx.x, warp = i >> 5, lane = i & 31;
    const float v = bfr(bfr(dn[(size_t)r * HC_DN + i]) / 4.0f);
    const float a = bfr(v / (1.0f + __expf(-v)));
    float am = fabsf(a);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    uint32_t sc = 127u;
    float inv = 0.f;
    if (am > 0.f) {
        uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
        u = u < 1u ? 1u : (u > 254u ? 254u : u);
        inv = __uint_as_float((254u - u) << 23);
        sc = u;
    }
    __nv_fp8_e4m3 q(a * inv);
    xq[(size_t)r * HC_R + i] = q.__x;
    if (lane == 0) xs[(size_t)r * 8 + warp] = (uint8_t)sc;
}
// up [M][SD] f32, normed [M][SD], mixed [M][D]; grid (D/256, M)
extern "C" __global__ void hc_mix_b(const float* __restrict__ up, const bf16* __restrict__ normed, bf16* __restrict__ mixed) { PDL_ENTRY 
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= D) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) { const size_t e = (size_t)r * SD + s * D + d; acc += bfr(bfr(sigm(bfr(up[e]))) * ld(normed + e)); }
    mixed[(size_t)r * D + d] = __float2bfloat16_rn(acc / 4.0f);
}
// Small-M fused writeback + next hc_norm: 4 parallel blocks per row (grid (4, M) x 512) for high SM occupancy at M < 16
extern "C" __global__ void __launch_bounds__(512) hc_wb_norm_s4_b(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ slots, const float* __restrict__ wts, int nslots, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, bf16* __restrict__ normed) { PDL_ENTRY
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t base = (size_t)r * SD + (size_t)s * D;
    const float injs = inj[r * 4 + s];
    float vals[4], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int d = tid + k * 512;
        float b;
        if (branch_bf) {
            b = ld(branch_bf + (size_t)r * D + d);
        } else {
            float a = 0.f;
            for (int j = 0; j < nslots; j++) {
                float v;
                if (sb && j < MOE_TOPK) v = ld(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else if (sd_bf && j == MOE_TOPK) v = ld(sd_bf + (size_t)r * D + d);
                else v = bfr(slots[((size_t)r * MOE_NSLOTS + j) * D + d]);
                a += v * wts[r * MOE_NSLOTS + j];
            }
            b = bfr(a);
        }
        const float hv = bfr(ld(h + base + d) + bfr(b * injs));
        h[base + d] = __float2bfloat16_rn(hv);
        vals[k] = hv;
        ss += hv * hv;
    }
    const float rinv = 1.0f / sqrtf(block_sum(ss) / D + 1e-6f);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int d = tid + k * 512;
        normed[base + d] = __float2bfloat16_rn(vals[k] * rinv * (1.0f + ld(nw + (size_t)s * D + d)));
    }
}
// Fused writeback + next hc_norm + optional next hc_inject (eliminates 79x 64 MiB normed re-reads at M >= 64!). grid M x 1024
extern "C" __global__ void __launch_bounds__(1024) hc_wb_norm_b(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ slots, const float* __restrict__ wts, int nslots, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, bf16* __restrict__ normed,
        const bf16* __restrict__ inj_w, float* __restrict__ inj_out) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t ro = (size_t)r * SD;
    float b[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int d = tid + k * 1024;
        if (branch_bf) {
            b[k] = ld(branch_bf + (size_t)r * D + d);
        } else if (nslots < 0) {
            b[k] = bfr(slots[(size_t)r * D + d] + ld(sd_bf + (size_t)r * D + d) * wts[r * MOE_NSLOTS + MOE_TOPK]);
        } else {
            float a = 0.f;
            for (int j = 0; j < nslots; j++) {
                float v;
                if (sb && j < MOE_TOPK) v = ld(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else if (sd_bf && j == MOE_TOPK) v = ld(sd_bf + (size_t)r * D + d);
                else v = bfr(slots[((size_t)r * MOE_NSLOTS + j) * D + d]);
                a += v * wts[r * MOE_NSLOTS + j];
            }
            b[k] = bfr(a);
        }
    }
    const float inj0 = inj[r * 4 + 0], inj1 = inj[r * 4 + 1], inj2 = inj[r * 4 + 2], inj3 = inj[r * 4 + 3];
    const float injs[4] = {inj0, inj1, inj2, inj3};
    float ia0 = 0.f, ia1 = 0.f, ia2 = 0.f, ia3 = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) {
        const size_t so = (size_t)s * D;
        const float h0 = bfr(ld(h + ro + so + tid) + bfr(b[0] * injs[s]));
        const float h1 = bfr(ld(h + ro + so + tid + 1024) + bfr(b[1] * injs[s]));
        h[ro + so + tid] = __float2bfloat16_rn(h0);
        h[ro + so + tid + 1024] = __float2bfloat16_rn(h1);
        const float ss = block_sum(h0 * h0 + h1 * h1);
        const float rinv = 1.0f / sqrtf(ss / D + 1e-6f);
        const bf16 n0 = __float2bfloat16_rn(h0 * rinv * (1.0f + ld(nw + so + tid)));
        const bf16 n1 = __float2bfloat16_rn(h1 * rinv * (1.0f + ld(nw + so + tid + 1024)));
        normed[ro + so + tid] = n0;
        normed[ro + so + tid + 1024] = n1;
        if (inj_w) {
            const float nf0 = __bfloat162float(n0), nf1 = __bfloat162float(n1);
            const size_t o0 = so + tid, o1 = so + tid + 1024;
            ia0 = fmaf(nf0, ld(inj_w + (size_t)0 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)0 * SD + o1), ia0));
            ia1 = fmaf(nf0, ld(inj_w + (size_t)1 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)1 * SD + o1), ia1));
            ia2 = fmaf(nf0, ld(inj_w + (size_t)2 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)2 * SD + o1), ia2));
            ia3 = fmaf(nf0, ld(inj_w + (size_t)3 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)3 * SD + o1), ia3));
        }
    }
    if (inj_w) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ia0 += __shfl_xor_sync(0xffffffffu, ia0, o);
            ia1 += __shfl_xor_sync(0xffffffffu, ia1, o);
            ia2 += __shfl_xor_sync(0xffffffffu, ia2, o);
            ia3 += __shfl_xor_sync(0xffffffffu, ia3, o);
        }
        __shared__ float ism[4][32];
        const int w = tid >> 5, l = tid & 31;
        if (l == 0) { ism[0][w] = ia0; ism[1][w] = ia1; ism[2][w] = ia2; ism[3][w] = ia3; }
        __syncthreads();
        if (tid < 4) {
            float sv = 0.f;
#pragma unroll
            for (int j = 0; j < 32; j++) sv += ism[tid][j];
            const float v = bfr(bfr(sv) / 4.0f);
            inj_out[r * 4 + tid] = bfr(2.0f * bfr(sigm(v)));
        }
    }
}

// branch [M][D] bf16 or slots [M][nslots][D] f32 with wts [M][9]; inj [M][4]; grid (D/256, M)
extern "C" __global__ void hc_writeback_b(bf16* __restrict__ h, const bf16* __restrict__ branch, const float* __restrict__ slots,
                                          const float* __restrict__ wts, int nslots, const float* __restrict__ inj, const bf16* __restrict__ sb,
                                          const bf16* __restrict__ sd_bf) { PDL_ENTRY 
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= D) return;
    float b;
    if (branch) b = ld(branch + (size_t)r * D + d);
    else if (nslots < 0) b = bfr(slots[(size_t)r * D + d] + ld(sd_bf + (size_t)r * D + d) * wts[r * MOE_NSLOTS + MOE_TOPK]);
    else {   // sb (FERRITE_MOE_BF16): expert slots 0..7 as bf16 [M][8][D], sd_bf: slot 8 (shared) as bf16 [M][D]
        float a = 0.f;
        for (int k = 0; k < nslots; k++) {
            float v;
            if (sb && k < MOE_TOPK) v = ld(sb + ((size_t)r * MOE_TOPK + k) * D + d);
            else if (sd_bf && k == MOE_TOPK) v = ld(sd_bf + (size_t)r * D + d);
            else v = bfr(slots[((size_t)r * MOE_NSLOTS + k) * D + d]);
            a += v * wts[r * MOE_NSLOTS + k];
        }
        b = bfr(a);
    }
#pragma unroll
    for (int s = 0; s < S; s++) { const size_t e = (size_t)r * SD + s * D + d; h[e] = __float2bfloat16_rn(ld(h + e) + bfr(b * inj[r * 4 + s])); }
}

// ---------------- Gated DeltaNet (16 K heads x 128, 32 V heads x 128 -> QKV=8192=SD) ----------------
extern "C" __global__ void gdn_conv_b(const bf16* __restrict__ P, bf16* __restrict__ cstate, const bf16* __restrict__ cw, bf16* __restrict__ act, const int* __restrict__ seg,
                                      bf16* __restrict__ curb, int verify) { PDL_ENTRY 
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= SD) return;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    bf16* st = cstate + (size_t)slot * 3 * SD;
    float x0 = ld(st + c), x1 = ld(st + SD + c), x2 = ld(st + 2 * SD + c);
    const float w0 = ld(cw + c * 4 + 0), w1 = ld(cw + c * 4 + 1), w2 = ld(cw + c * 4 + 2), w3 = ld(cw + c * 4 + 3);
    for (int r = r0; r < r1; r++) {
        const float cur = ld(P + (size_t)r * SD + c);
        float acc = w0 * x0;
        acc += w1 * x1;
        acc += w2 * x2;
        acc += w3 * cur;
        act[(size_t)r * SD + c] = __float2bfloat16_rn(acc / (1.0f + expf(-acc)));
        if (curb) curb[(size_t)r * SD + c] = P[(size_t)r * SD + c];
        x0 = x1; x1 = x2; x2 = cur;
    }
    if (!verify) { st[c] = __float2bfloat16_rn(x0); st[SD + c] = __float2bfloat16_rn(x1); st[2 * SD + c] = __float2bfloat16_rn(x2); }
}
// Vectorized 4-wide (uint2) GDN depthwise conv1d for short segments (B=1..15): 4x fewer memory ops, 128B coalesced! grid (SD/1024, nseg) x 256.
extern "C" __global__ void __launch_bounds__(256) gdn_conv_v4_b(const bf16* __restrict__ P, bf16* __restrict__ cstate, const bf16* __restrict__ cw,
        bf16* __restrict__ act, const int* __restrict__ seg, bf16* __restrict__ curb, int verify) { PDL_ENTRY
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= SD) return;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    bf16* st = cstate + (size_t)slot * 3 * SD;
    auto unp4 = [](uint2 v, float* f) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    };
    auto pck4 = [](const float* f) -> uint2 {
        const __nv_bfloat162 a = __floats2bfloat162_rn(f[0], f[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(f[2], f[3]);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    };
    const uint4 wa = *reinterpret_cast<const uint4*>(cw + c * 4), wb = *reinterpret_cast<const uint4*>(cw + c * 4 + 8);
    float w[16];
    unp4(make_uint2(wa.x, wa.y), w); unp4(make_uint2(wa.z, wa.w), w + 4);
    unp4(make_uint2(wb.x, wb.y), w + 8); unp4(make_uint2(wb.z, wb.w), w + 12);
    float x0[4], x1[4], x2[4];
    unp4(*reinterpret_cast<const uint2*>(st + c), x0);
    unp4(*reinterpret_cast<const uint2*>(st + SD + c), x1);
    unp4(*reinterpret_cast<const uint2*>(st + 2 * SD + c), x2);
    for (int r = r0; r < r1; r++) {
        const uint2 raw = *reinterpret_cast<const uint2*>(P + (size_t)r * SD + c);
        float cur[4], o[4];
        unp4(raw, cur);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float acc = w[4 * e] * x0[e];
            acc += w[4 * e + 1] * x1[e];
            acc += w[4 * e + 2] * x2[e];
            acc += w[4 * e + 3] * cur[e];
            o[e] = acc / (1.0f + expf(-acc));
            x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = cur[e];
        }
        *reinterpret_cast<uint2*>(act + (size_t)r * SD + c) = pck4(o);
        if (curb) *reinterpret_cast<uint2*>(curb + (size_t)r * SD + c) = raw;
    }
    if (!verify) {
        *reinterpret_cast<uint2*>(st + c) = pck4(x0);
        *reinterpret_cast<uint2*>(st + SD + c) = pck4(x1);
        *reinterpret_cast<uint2*>(st + 2 * SD + c) = pck4(x2);
    }
}
extern "C" __global__ void gdn_conv_commit_b(bf16* __restrict__ cstate, const bf16* __restrict__ curb, const int* __restrict__ cseg) { PDL_ENTRY 
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= SD) return;
    const int r0 = cseg[3 * blockIdx.y], n = cseg[3 * blockIdx.y + 1], slot = cseg[3 * blockIdx.y + 2];
    bf16* st = cstate + (size_t)slot * 3 * SD;
    bf16 x0 = st[c], x1 = st[SD + c], x2 = st[2 * SD + c];
    for (int r = r0; r < r0 + n; r++) { x0 = x1; x1 = x2; x2 = curb[(size_t)r * SD + c]; }
    st[c] = x0; st[SD + c] = x1; st[2 * SD + c] = x2;
}
// act [M][SD] bf16, z [M][4096] bf16, ba [M][64] f32, state per slot [32][128][128] f32; gout [M][4096]; grid (32, nseg) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_head_b(const bf16* __restrict__ act, const bf16* __restrict__ z, const float* __restrict__ ba,
        const bf16* __restrict__ A_log, const bf16* __restrict__ dt_bias, const bf16* __restrict__ normw, float* __restrict__ state, bf16* __restrict__ gout,
        const int* __restrict__ seg, float* __restrict__ gbuf, float* __restrict__ dbuf, float* __restrict__ kbuf, int verify) { PDL_ENTRY 
    const int hv = blockIdx.x, hk = hv / GDN_VPK, j = threadIdx.x;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    __shared__ float q[128], k[128];
    extern __shared__ float Ssm[];
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    for (int i = 0; i < 128; i++) Ssm[i * 128 + j] = Sg[i * 128];
    float* Sr = Ssm + j;
    const float dtb = ld(dt_bias + hv), al = expf(ld(A_log + hv)), nw = ld(normw + j);
    for (int r = r0; r < r1; r++) {
        const bf16* a_ = act + (size_t)r * SD;
        float qv = ld(a_ + hk * 128 + j), kv = ld(a_ + 2048 + hk * 128 + j);
        float qss = block_sum(qv * qv), kss = block_sum(kv * kv);
        q[j] = qv * (1.0f / sqrtf(qss + 1e-6f)) * (1.0f / sqrtf(128.0f));
        k[j] = kv * (1.0f / sqrtf(kss + 1e-6f));
        __syncthreads();
        const float b = bfr(ba[r * GDN_BA + hv]), a = bfr(ba[r * GDN_BA + GDN_NV + hv]);
        const float xa = a + dtb;
        const float sp = xa > 20.f ? xa : log1pf(expf(xa));
        const float g = expf(-al * sp);
        const float beta = bfr(sigm(b));
        float kvs = 0.f;
        for (int i = 0; i < 128; i++) { float s = Sr[i * 128] * g; Sr[i * 128] = s; kvs = fmaf(s, k[i], kvs); }
        const float delta = (ld(a_ + 4096 + hv * 128 + j) - kvs) * beta;
        float y = 0.f;
        for (int i = 0; i < 128; i++) { float s = fmaf(k[i], delta, Sr[i * 128]); Sr[i * 128] = s; y = fmaf(s, q[i], y); }
        if (dbuf) dbuf[(size_t)r * GDN_VDIM + hv * 128 + j] = delta;
        if (j == 0) gbuf[r * GDN_NV + hv] = g;
        if (hv % GDN_VPK == 0) kbuf[(size_t)r * 2048 + hk * 128 + j] = k[j];
        y = bfr(y);
        const float yss = block_sum(y * y);
        const float rinv = 1.0f / sqrtf(yss / 128.0f + 1e-6f);
        const float yn = bfr(bfr(y * rinv) * nw);
        gout[(size_t)r * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(yn * sigm(ld(z + (size_t)r * GDN_VDIM + hv * 128 + j)));
        __syncthreads();
    }
    if (!verify) for (int i = 0; i < 128; i++) Sg[i * 128] = Ssm[i * 128 + j];
}
extern "C" __global__ void __launch_bounds__(128) gdn_commit_b(float* __restrict__ state, const float* __restrict__ gbuf, const float* __restrict__ dbuf,
        const float* __restrict__ kbuf, const int* __restrict__ cseg) { PDL_ENTRY 
    const int hv = blockIdx.x, hk = hv / GDN_VPK, j = threadIdx.x;
    const int r0 = cseg[3 * blockIdx.y], n = cseg[3 * blockIdx.y + 1], slot = cseg[3 * blockIdx.y + 2];
    if (n == 0) return;
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    for (int i = 0; i < 128; i++) {
        float s = Sg[i * 128];
        for (int r = r0; r < r0 + n; r++) { s = s * gbuf[r * GDN_NV + hv]; s = fmaf(kbuf[(size_t)r * 2048 + hk * 128 + i], dbuf[(size_t)r * GDN_VDIM + hv * 128 + j], s); }
        Sg[i * 128] = s;
    }
}

// ---------------- full attention (16 Q / 2 KV x 256, Q_PER_KV = 8) ----------------
// qg [M][8192], kf/vf [M][512] f32; per-slot caches [maxpos][2][256] bf16; grid (18, M) x 256
extern "C" __global__ void __launch_bounds__(256) attn_prep_b(const bf16* __restrict__ qg, const float* __restrict__ kf, const float* __restrict__ vf,
        const bf16* __restrict__ qn, const bf16* __restrict__ kn, const float* __restrict__ inv_freq, const int* __restrict__ rpos, const int* __restrict__ rslot,
        int maxpos, bf16* __restrict__ qout, bf16* __restrict__ kcache, bf16* __restrict__ vcache) { PDL_ENTRY 
    const int hb = blockIdx.x, d = threadIdx.x, r = blockIdx.y, pos = rpos[r];
    const bool isq = hb < ATTN_NQ;
    const float x = isq ? ld(qg + (size_t)r * ATTN_QG + hb * 512 + d) : bfr(kf[r * 512 + (hb - ATTN_NQ) * 256 + d]);
    const float ss = block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 256.0f + 1e-6f);
    __shared__ float xn[256];
    xn[d] = bfr(x * rinv * (1.0f + ld((isq ? qn : kn) + d)));
    __syncthreads();
    float o = xn[d];
    if (d < 64) {
        const float ang = (float)pos * inv_freq[d & 31];
        const float c = cosf(ang), s = sinf(ang);
        o = d < 32 ? xn[d] * c - xn[d + 32] * s : xn[d - 32] * s + xn[d] * c;
    }
    if (isq) qout[(size_t)r * ATTN_QOUT + hb * 256 + d] = __float2bfloat16_rn(o);
    else {
        const int kh = hb - ATTN_NQ;
        const size_t base = (size_t)rslot[r] * maxpos * 512 + ((size_t)pos * 2 + kh) * 256 + d;
        kcache[base] = __float2bfloat16_rn(o);
        vcache[base] = __float2bfloat16_rn(vf[r * 512 + kh * 256 + d]);
    }
}
// grid (16, M) x 256; smem CH*4
#define CH 4096
extern "C" __global__ void __launch_bounds__(256) attn_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, bf16* __restrict__ gated,
        const int* __restrict__ sel, const int* __restrict__ ncomp) { PDL_ENTRY 
    __shared__ float sc[CH];
    __shared__ float qs[256];
    const int h = blockIdx.x, kh = h / ATTN_QPKV, d = threadIdx.x, lane = d & 31, warp = d >> 5, r = blockIdx.y;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    const int* sl = sel + (size_t)r * 512;
#define KEY(t) (comp > 0 ? ((t) < 2048 ? 4 * sl[(t) >> 2] + ((t) & 3) : 4 * comp + (t) - 2048) : (t))
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    qs[d] = ld(q + (size_t)r * ATTN_QOUT + h * 256 + d);
    __syncthreads();
    float m = -INFINITY, l = 0.f, o = 0.f;
    for (int c0 = 0; c0 < n; c0 += CH) {
        const int cn = min(CH, n - c0);
        for (int t = warp; t < cn; t += 8) {
            const bf16* kr = kc + ((size_t)KEY(c0 + t) * 2 + kh) * 256;
            float a = 0.f;
            for (int i = lane; i < 256; i += 32) a += qs[i] * ld(kr + i);
            for (int oo = 16; oo > 0; oo >>= 1) a += __shfl_xor_sync(0xffffffffu, a, oo);
            if (lane == 0) sc[t] = a * 0.0625f;
        }
        __syncthreads();
        float mc = -INFINITY;
        for (int t = d; t < cn; t += 256) mc = fmaxf(mc, sc[t]);
        mc = block_max(mc);
        const float mn = fmaxf(m, mc), alpha = expf(m - mn);
        float lc = 0.f;
        for (int t = d; t < cn; t += 256) { float p = expf(sc[t] - mn); sc[t] = p; lc += p; }
        lc = block_sum(lc);
        float oc = 0.f;
        for (int t = 0; t < cn; t++) oc += sc[t] * ld(vc + ((size_t)KEY(c0 + t) * 2 + kh) * 256 + d);
        l = l * alpha + lc; o = o * alpha + oc; m = mn;
        __syncthreads();
    }
    o = bfr(o / l);
    const float gt = ld(qg + (size_t)r * ATTN_QG + h * 512 + 256 + d);
    gated[(size_t)r * ATTN_QOUT + h * 256 + d] = __float2bfloat16_rn(o / (1.0f + expf(-gt)));
}

// ---------------- MoE (256 experts, top-8, I=512, + shared expert slot 8) ----------------
struct ExpPtr { const uint8_t *gc, *gs, *uc, *us, *dc, *ds; float wg, wu, wd, pad; };
struct MatTab { const uint8_t* codes; const uint8_t* scales; const bf16* x; float* y; float ws2; int pad; };
// logits [M][256], shared_logit [M], mixed [M][2048], gu_out [M][16][512], act [M][8][512], dn_out [M][9][2048],
// gu_tab [M][16], dn_tab [M][8], wts [M][9], ids [M][8]. grid M x 256
extern "C" __global__ void __launch_bounds__(256) moe_topk_b(const float* __restrict__ logits, const float* __restrict__ shared_logit,
        const ExpPtr* __restrict__ ep, const bf16* __restrict__ mixed, float* __restrict__ gu_out, const bf16* __restrict__ act, float* __restrict__ dn_out,
        MatTab* __restrict__ gu_tab, MatTab* __restrict__ dn_tab, float* __restrict__ wts, int* __restrict__ ids_out) { PDL_ENTRY 
    __shared__ float v[MOE_NE];
    __shared__ int sel[MOE_TOPK];
    __shared__ float sl[MOE_TOPK];
    __shared__ float wv[8]; __shared__ int wi[8];
    const int t = threadIdx.x, r = blockIdx.x;
    v[t] = logits[r * MOE_NE + t];
    __syncthreads();
    for (int k = 0; k < MOE_TOPK; k++) {
        float bv = v[t]; int bi = t;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = bv; wi[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = wv[0]; int i0 = wi[0];
            for (int w = 1; w < 8; w++) if (wv[w] > b || (wv[w] == b && wi[w] < i0)) { b = wv[w]; i0 = wi[w]; }
            sel[k] = i0; sl[k] = b; v[i0] = -INFINITY;
        }
        __syncthreads();
    }
    if (t == 0) {
        const float mx = sl[0];
        float sum = 0.f;
        for (int k = 0; k < MOE_TOPK; k++) sum += expf(sl[k] - mx);
        for (int k = 0; k < MOE_TOPK; k++) { wts[r * MOE_NSLOTS + k] = bfr(expf(sl[k] - mx) / sum); ids_out[r * MOE_TOPK + k] = sel[k]; }
        wts[r * MOE_NSLOTS + MOE_TOPK] = bfr(sigm(bfr(shared_logit[r])));
    }
    if (t < MOE_TOPK && gu_tab && dn_tab) {
        const ExpPtr e = ep[sel[t]];
        const bf16* mx = mixed + (size_t)r * D;
        float* gu = gu_out + (size_t)r * MOE_GU_TOT;
        gu_tab[r * (2 * MOE_TOPK) + 2 * t]     = MatTab{e.gc, e.gs, mx, gu + (2 * t) * MOE_I, e.wg, 0};
        gu_tab[r * (2 * MOE_TOPK) + 2 * t + 1] = MatTab{e.uc, e.us, mx, gu + (2 * t + 1) * MOE_I, e.wu, 0};
        dn_tab[r * MOE_TOPK + t]               = MatTab{e.dc, e.ds, act + (size_t)r * MOE_ACT_TOT + t * MOE_I, dn_out + ((size_t)r * MOE_NSLOTS + t) * D, e.wd, 0};
    }
}
// Fast vectorized BF16 dot-product for shared_expert_gate (N=1, K=2048): 8 rows/CTA, 4 KiB SMEM weight reuse, uint4 loads!
// Replaces un-pipelined tc_dense_f0_r32_c8 for N=1 at M>=64 (-10+ ms on M=4096 prefill, 100% bit-exact!). grid ceil(M/8) x 256.
extern "C" __global__ void __launch_bounds__(256) sgate_dot_b(const bf16* __restrict__ w, const bf16* __restrict__ x, float* __restrict__ out, int M) { PDL_ENTRY
    __shared__ __align__(16) bf16 sw[D];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Load w [2048] bf16 = 4096 B = 256 x uint4 (1 uint4/thread!)
    *reinterpret_cast<uint4*>(sw + tid * 8) = *reinterpret_cast<const uint4*>(w + tid * 8);
    __syncthreads();
    const int r = (int)blockIdx.x * 8 + warp;
    if (r >= M) return;
    const bf16* xr = x + (size_t)r * D;
    float acc = 0.f;
#pragma unroll
    for (int i = lane * 8; i < D; i += 256) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + i);
        const uint4 wv = *reinterpret_cast<const uint4*>(sw + i);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc))));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[r] = acc;
}
// Fused BF16 Tensor Core MMA for GDN in_proj_b (32) + in_proj_a (32) -> ba [M, 64] f32 at M>=64.
// Replaces un-pipelined tc_multi_f0_r32_c8 on N=32+32 (-12+ ms on M=4096 prefill, 100% bit-exact!). grid ceil(M/32) x 128.
extern "C" __global__ void __launch_bounds__(128, 4) gdn_ba_mma_b(
        const bf16* __restrict__ wb, const bf16* __restrict__ wa, const bf16* __restrict__ X, float* __restrict__ ba, int M) { PDL_ENTRY
    // M bit 30 = FERRITE_PIPE_RACEFIX: barrier after each K step. Without it a warp that finishes step `it` early issues the
    // cp.async of step it+2 into the stage buffer the other warps are still reading (two-stage ring): random results at M >= 64.
    const int pipefix = M >> 30; M &= 0x3fffffff;
    constexpr int BK = 64, TM = 32, TN = 64, NST = 2;
    constexpr int WB = TN * BK, XB = TM * BK, STB = WB + XB;
    __shared__ __align__(16) bf16 sm[NST * STB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = (int)blockIdx.x * TM;
    const int n0 = warp * 16, rA = n0 + g, rB = rA + 8;
    float acc[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; }
    auto stage = [&](int it, int b) {
        bf16* sW = sm + b * STB;
        bf16* sX = sW + WB;
        const int kb = it * BK;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * 128;
            const int r = i >> 3, ch = i & 7;
            const bf16* src = (r < 32) ? (wb + (size_t)r * D + kb + ch * 8) : (wa + (size_t)(r - 32) * D + kb + ch * 8);
            const uint32_t daddr = (uint32_t)__cvta_generic_to_shared(sW + r * BK + ((ch ^ (r & 7)) << 3));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(daddr), "l"(src));
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = tid + j * 128;
            const int tok = i >> 3, ch = i & 7, mr = m0 + tok;
            const uint32_t daddr = (uint32_t)__cvta_generic_to_shared(sX + tok * BK + ((ch ^ (tok & 7)) << 3));
            if (mr < M) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(daddr), "l"(X + (size_t)mr * D + kb + ch * 8));
            else        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(daddr), "l"(X));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int nit = D / BK;
    stage(0, 0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        if (it + 1 < nit) stage(it + 1, (it + 1) & 1);
        if (it + 1 < nit) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else              asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const bf16* sW = sm + (it & 1) * STB;
        const bf16* sX = sW + WB;
#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int o0 = (((sub * 2) ^ g) << 3) + 2 * t;
            const int o1 = (((sub * 2 + 1) ^ g) << 3) + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sW + rA * BK + o0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sW + rB * BK + o0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sW + rA * BK + o1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sW + rB * BK + o1);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int xr = c * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sX + xr * BK + o0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sX + xr * BK + o1);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (pipefix) __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const int mr0 = m0 + c * 8 + 2 * t, mr1 = mr0 + 1;
        if (mr0 < M) { ba[(size_t)mr0 * GDN_BA + rA] = acc[c][0]; ba[(size_t)mr0 * GDN_BA + rB] = acc[c][2]; }
        if (mr1 < M) { ba[(size_t)mr1 * GDN_BA + rA] = acc[c][1]; ba[(size_t)mr1 * GDN_BA + rB] = acc[c][3]; }
    }
}
// Fused BF16 Tensor Core MMA for MoE router gate (N=256) + shared_expert_gate (N=1) in ONE single read of X!
// Reads b.mixed ONCE instead of 3x (-12+ ms on M=4096 prefill, 100% bit-exact!). grid ceil(M/32) x 256, dyn smem = 74240 B.
extern "C" __global__ void __launch_bounds__(256, 1) router_gate_mma_b(
        const bf16* __restrict__ wg, const bf16* __restrict__ ws, const bf16* __restrict__ X,
        float* __restrict__ rlog, float* __restrict__ slog, int M) { PDL_ENTRY
    const int pipefix = M >> 30; M &= 0x3fffffff;   // FERRITE_PIPE_RACEFIX, see gdn_ba_mma_b
    extern __shared__ __align__(16) bf16 rg_sm[];
    constexpr int BK = 64, TM = 32, TN = 256, NST = 2;
    constexpr int WB = TN * BK, XB = TM * BK, SB = BK, STB = WB + XB + SB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = (int)blockIdx.x * TM;
    const int n0 = warp * 32;
    float acc[2][4][4];
#pragma unroll
    for (int ni = 0; ni < 2; ni++) for (int c = 0; c < 4; c++) acc[ni][c][0] = acc[ni][c][1] = acc[ni][c][2] = acc[ni][c][3] = 0.f;
    float sg_acc[4] = {0.f, 0.f, 0.f, 0.f};
    auto stage = [&](int it, int b) {
        bf16* sW = rg_sm + b * STB;
        bf16* sX = sW + WB;
        bf16* sS = sX + XB;
        const int kb = it * BK;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + j * 256;
            const int r = i >> 3, ch = i & 7;
            const uint32_t daddr = (uint32_t)__cvta_generic_to_shared(sW + r * BK + ((ch ^ (r & 7)) << 3));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(daddr), "l"(wg + (size_t)r * D + kb + ch * 8));
        }
        {
            const int tok = tid >> 3, ch = tid & 7, mr = m0 + tok;
            const uint32_t daddr = (uint32_t)__cvta_generic_to_shared(sX + tok * BK + ((ch ^ (tok & 7)) << 3));
            if (mr < M) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(daddr), "l"(X + (size_t)mr * D + kb + ch * 8));
            else        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(daddr), "l"(X));
        }
        if (tid < 8) {
            const uint32_t daddr = (uint32_t)__cvta_generic_to_shared(sS + tid * 8);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(daddr), "l"(ws + kb + tid * 8));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int nit = D / BK;
    stage(0, 0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        if (it + 1 < nit) stage(it + 1, (it + 1) & 1);
        if (it + 1 < nit) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else              asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const bf16* sW = rg_sm + (it & 1) * STB;
        const bf16* sX = sW + WB;
        const bf16* sS = sX + XB;
        // Piggyback sgate dot product on already-staged sX (4 tokens per warp, 0 extra DRAM reads!)
        const uint32_t sw2 = *reinterpret_cast<const uint32_t*>(sS + lane * 2);
        const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw2));
        const int s_ch = lane >> 2, s_in = (lane & 3) * 2;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int tok = warp * 4 + k;
            const uint32_t sx2 = *reinterpret_cast<const uint32_t*>(sX + tok * BK + ((s_ch ^ (tok & 7)) << 3) + s_in);
            const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sx2));
            sg_acc[k] = fmaf(fx2.x, fw2.x, fmaf(fx2.y, fw2.y, sg_acc[k]));
        }
#pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            const int o0 = (((sub * 2) ^ g) << 3) + 2 * t;
            const int o1 = (((sub * 2 + 1) ^ g) << 3) + 2 * t;
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int xr = c * 8 + g;
                b0[c] = *reinterpret_cast<const uint32_t*>(sX + xr * BK + o0);
                b1[c] = *reinterpret_cast<const uint32_t*>(sX + xr * BK + o1);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int rA = n0 + ni * 16 + g, rB = rA + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sW + rA * BK + o0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sW + rB * BK + o0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sW + rA * BK + o1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sW + rB * BK + o1);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[ni][c][0]), "+f"(acc[ni][c][1]), "+f"(acc[ni][c][2]), "+f"(acc[ni][c][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[c]), "r"(b1[c]));
                }
            }
        }
        if (pipefix) __syncthreads();
    }
#pragma unroll
    for (int ni = 0; ni < 2; ni++) {
        const int rA = n0 + ni * 16 + g, rB = rA + 8;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int mr0 = m0 + c * 8 + 2 * t, mr1 = mr0 + 1;
            if (mr0 < M) { rlog[(size_t)mr0 * MOE_NE + rA] = acc[ni][c][0]; rlog[(size_t)mr0 * MOE_NE + rB] = acc[ni][c][2]; }
            if (mr1 < M) { rlog[(size_t)mr1 * MOE_NE + rA] = acc[ni][c][1]; rlog[(size_t)mr1 * MOE_NE + rB] = acc[ni][c][3]; }
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        float v = sg_acc[k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const int mr = m0 + warp * 4 + k;
        if (lane == 0 && mr < M) slog[mr] = v;
    }
}
// Fused moe_topk_b + 16-point Walsh-Hadamard Transform (H_16) on mixed [M][D] -> mixed_h16 [M][D] (zero extra kernel launch!)
extern "C" __global__ void __launch_bounds__(256) moe_topk_h16_b(const float* __restrict__ logits, const float* __restrict__ shared_logit,
        const ExpPtr* __restrict__ ep, const bf16* __restrict__ mixed, bf16* __restrict__ mixed_h16,
        float* __restrict__ gu_out, const bf16* __restrict__ act, float* __restrict__ dn_out,
        MatTab* __restrict__ gu_tab, MatTab* __restrict__ dn_tab, float* __restrict__ wts, int* __restrict__ ids_out) { PDL_ENTRY
    __shared__ float v[MOE_NE];
    __shared__ int sel[MOE_TOPK];
    __shared__ float sl[MOE_TOPK];
    __shared__ float wv[8]; __shared__ int wi[8];
    const int t = threadIdx.x, r = blockIdx.x;
    v[t] = logits[r * MOE_NE + t];
    __syncthreads();
    for (int k = 0; k < MOE_TOPK; k++) {
        float bv = v[t]; int bi = t;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = bv; wi[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = wv[0]; int i0 = wi[0];
            for (int w = 1; w < 8; w++) if (wv[w] > b || (wv[w] == b && wi[w] < i0)) { b = wv[w]; i0 = wi[w]; }
            sel[k] = i0; sl[k] = b; v[i0] = -INFINITY;
        }
        __syncthreads();
    }
    if (t == 0) {
        const float mx = sl[0];
        float sum = 0.f;
        for (int k = 0; k < MOE_TOPK; k++) sum += expf(sl[k] - mx);
        for (int k = 0; k < MOE_TOPK; k++) { wts[r * MOE_NSLOTS + k] = bfr(expf(sl[k] - mx) / sum); ids_out[r * MOE_TOPK + k] = sel[k]; }
        wts[r * MOE_NSLOTS + MOE_TOPK] = bfr(sigm(bfr(shared_logit[r])));
    }
    const bf16* src = mixed + (size_t)r * D;
    bf16* dst = mixed_h16 + (size_t)r * D;
    const int hlane = t & 15;
#pragma unroll
    for (int off = 0; off < D; off += 256) {
        float x = __bfloat162float(src[off + t]);
#pragma unroll
        for (int mask = 1; mask < 16; mask <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, x, mask);
            x = (hlane & mask) ? (o - x) : (x + o);
        }
        dst[off + t] = __float2bfloat16_rn(x * 0.25f);
    }
}
// Fused moe_topk_b + 32-point Walsh-Hadamard Transform (H_32) on mixed [M][D] -> mixed_h16 [M][D] (5 warp shuffles, zero SMEM!)
extern "C" __global__ void __launch_bounds__(256) moe_topk_h32_b(const float* __restrict__ logits, const float* __restrict__ shared_logit,
        const ExpPtr* __restrict__ ep, const bf16* __restrict__ mixed, bf16* __restrict__ mixed_h32,
        float* __restrict__ gu_out, const bf16* __restrict__ act, float* __restrict__ dn_out,
        MatTab* __restrict__ gu_tab, MatTab* __restrict__ dn_tab, float* __restrict__ wts, int* __restrict__ ids_out) { PDL_ENTRY
    __shared__ float v[MOE_NE];
    __shared__ int sel[MOE_TOPK];
    __shared__ float sl[MOE_TOPK];
    __shared__ float wv[8]; __shared__ int wi[8];
    const int t = threadIdx.x, r = blockIdx.x;
    v[t] = logits[r * MOE_NE + t];
    __syncthreads();
    for (int k = 0; k < MOE_TOPK; k++) {
        float bv = v[t]; int bi = t;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = bv; wi[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = wv[0]; int i0 = wi[0];
            for (int w = 1; w < 8; w++) if (wv[w] > b || (wv[w] == b && wi[w] < i0)) { b = wv[w]; i0 = wi[w]; }
            sel[k] = i0; sl[k] = b; v[i0] = -INFINITY;
        }
        __syncthreads();
    }
    if (t == 0) {
        const float mx = sl[0];
        float sum = 0.f;
        for (int k = 0; k < MOE_TOPK; k++) sum += expf(sl[k] - mx);
        for (int k = 0; k < MOE_TOPK; k++) { wts[r * MOE_NSLOTS + k] = bfr(expf(sl[k] - mx) / sum); ids_out[r * MOE_TOPK + k] = sel[k]; }
        wts[r * MOE_NSLOTS + MOE_TOPK] = bfr(sigm(bfr(shared_logit[r])));
    }
    const bf16* src = mixed + (size_t)r * D;
    bf16* dst = mixed_h32 + (size_t)r * D;
    const int hlane = t & 31;
#pragma unroll
    for (int off = 0; off < D; off += 256) {
        float x = __bfloat162float(src[off + t]);
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, x, mask);
            x = (hlane & mask) ? (o - x) : (x + o);
        }
        dst[off + t] = __float2bfloat16_rn(x * 0.1767766952966369f);
    }
}
// grid ((4608+255)/256, M): gu [M][8192], act [M][4096], sg/su [M][512], sact [M][512]
extern "C" __global__ void moe_swiglu_b(const float* __restrict__ gu, bf16* __restrict__ act, const float* __restrict__ sg, const float* __restrict__ su, bf16* __restrict__ sact, int gbf) { PDL_ENTRY 
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    const bf16* gub = reinterpret_cast<const bf16*>(gu) + (size_t)r * MOE_GU_TOT;
    gu += (size_t)r * MOE_GU_TOT;
    if (i < MOE_ACT_TOT) {
        const int t = i / MOE_I, c = i % MOE_I;
        const float g = gbf ? ld(gub + (2 * t) * MOE_I + c) : bfr(gu[(2 * t) * MOE_I + c]);
        const float u = gbf ? ld(gub + (2 * t + 1) * MOE_I + c) : bfr(gu[(2 * t + 1) * MOE_I + c]);
        act[(size_t)r * MOE_ACT_TOT + i] = __float2bfloat16_rn(bfr(g / (1.0f + expf(-g))) * u);
    } else if (i < MOE_SWIGLU_TOT) {
        const int c = i - MOE_ACT_TOT;
        const float g = bfr(sg[r * MOE_I + c]), u = bfr(su[r * MOE_I + c]);
        sact[r * MOE_I + c] = __float2bfloat16_rn(bfr(g / (expf(-g) + 1.0f)) * u);
    }
}

// Fused SwiGLU + 16-point Walsh-Hadamard Transform (H_16) on routed expert activations (zero extra launch/memory!)
extern "C" __global__ void moe_swiglu_h16_b(const float* __restrict__ gu, bf16* __restrict__ act, const float* __restrict__ sg, const float* __restrict__ su, bf16* __restrict__ sact, int gbf) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    const bf16* gub = reinterpret_cast<const bf16*>(gu) + (size_t)r * MOE_GU_TOT;
    gu += (size_t)r * MOE_GU_TOT;
    if (i < MOE_ACT_TOT) {
        const int t = i / MOE_I, c = i % MOE_I;
        const float g = gbf ? ld(gub + (2 * t) * MOE_I + c) : bfr(gu[(2 * t) * MOE_I + c]);
        const float u = gbf ? ld(gub + (2 * t + 1) * MOE_I + c) : bfr(gu[(2 * t + 1) * MOE_I + c]);
        float v = __bfloat162float(__float2bfloat16_rn(bfr(g / (1.0f + expf(-g))) * u));
        const int lane = threadIdx.x & 15;
#pragma unroll
        for (int mask = 1; mask < 16; mask <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (o - v) : (v + o);
        }
        act[(size_t)r * MOE_ACT_TOT + i] = __float2bfloat16_rn(v * 0.25f);
    } else if (i < MOE_SWIGLU_TOT) {
        const int c = i - MOE_ACT_TOT;
        const float g = bfr(sg[r * MOE_I + c]), u = bfr(su[r * MOE_I + c]);
        sact[r * MOE_I + c] = __float2bfloat16_rn(bfr(g / (expf(-g) + 1.0f)) * u);
    }
}

// Fused SwiGLU + 32-point Walsh-Hadamard Transform (H_32) on routed expert activations (5 warp shuffles, zero extra launch!)
extern "C" __global__ void moe_swiglu_h32_b(const float* __restrict__ gu, bf16* __restrict__ act, const float* __restrict__ sg, const float* __restrict__ su, bf16* __restrict__ sact, int gbf) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    const bf16* gub = reinterpret_cast<const bf16*>(gu) + (size_t)r * MOE_GU_TOT;
    gu += (size_t)r * MOE_GU_TOT;
    if (i < MOE_ACT_TOT) {
        const int t = i / MOE_I, c = i % MOE_I;
        const float g = gbf ? ld(gub + (2 * t) * MOE_I + c) : bfr(gu[(2 * t) * MOE_I + c]);
        const float u = gbf ? ld(gub + (2 * t + 1) * MOE_I + c) : bfr(gu[(2 * t + 1) * MOE_I + c]);
        float v = __bfloat162float(__float2bfloat16_rn(bfr(g / (1.0f + expf(-g))) * u));
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, mask);
            v = (lane & mask) ? (o - v) : (v + o);
        }
        act[(size_t)r * MOE_ACT_TOT + i] = __float2bfloat16_rn(v * 0.1767766952966369f);
    } else if (i < MOE_SWIGLU_TOT) {
        const int c = i - MOE_ACT_TOT;
        const float g = bfr(sg[r * MOE_I + c]), u = bfr(su[r * MOE_I + c]);
        sact[r * MOE_I + c] = __float2bfloat16_rn(bfr(g / (expf(-g) + 1.0f)) * u);
    }
}

// 16-point Walsh-Hadamard Transform (H_16) in half-warp registers on BF16 tensor [M, K] (K multiple of 16)
extern "C" __global__ void h16_bf16_b(const bf16* __restrict__ src, bf16* __restrict__ dst, int n) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(src[i]);
    const int lane = threadIdx.x & 15;
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, mask);
        v = (lane & mask) ? (o - v) : (v + o);
    }
    dst[i] = __float2bfloat16_rn(v * 0.25f);
}

// ---------------- PLE (layer 1), sequential over a segment; tail per slot [9][SD] ----------------
extern "C" __global__ void __launch_bounds__(1024) ple_apply_b(bf16* __restrict__ h, const float* __restrict__ keys, const float* __restrict__ vals,
        const bf16* __restrict__ norm_key, const bf16* __restrict__ norm_query, const bf16* __restrict__ norm_conv, const bf16* __restrict__ cw,
        bf16* __restrict__ tails, const int* __restrict__ seg, bf16* __restrict__ nrb, int verify) { PDL_ENTRY 
    const int s = blockIdx.x;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    bf16* tailg = tails + (size_t)slot * 9 * SD;
    extern __shared__ bf16 tl[];
    for (int d = threadIdx.x; d < D; d += blockDim.x) for (int t = 0; t < 9; t++) tl[t * D + d] = tailg[t * SD + s * D + d];
    for (int r = r0; r < r1; r++) {
        bf16* hr = h + (size_t)r * SD;
        const float* kr = keys + (size_t)r * SD;
        const float* vr = vals + (size_t)r * D;
        float kss = 0.f, qss = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) { float k = bfr(kr[s * D + d]), q = ld(hr + s * D + d); kss += k * k; qss += q * q; }
        kss = block_sum(kss); qss = block_sum(qss);
        const float krinv = 1.0f / sqrtf(kss / D + 1e-6f), qrinv = 1.0f / sqrtf(qss / D + 1e-6f);
        float dot = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const int e = s * D + d;
            const float kn = bfr(bfr(kr[e]) * krinv * (1.0f + ld(norm_key + e)));
            const float qn = bfr(ld(hr + e) * qrinv * (1.0f + ld(norm_query + e)));
            dot += bfr(kn * qn);
        }
        dot = block_sum(dot);
        float gate = bfr(dot / sqrtf((float)D));
        gate = gate == 0.f ? 0.f : bfr(copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate));
        const float sg = bfr(sigm(gate));
        float gss = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) { float gv = bfr(sg * bfr(vr[d])); gss += gv * gv; }
        gss = block_sum(gss);
        const float grinv = 1.0f / sqrtf(gss / D + 1e-6f);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const int e = s * D + d;
            const float gv = bfr(sg * bfr(vr[d]));
            const float nr = bfr(gv * grinv * (1.0f + ld(norm_conv + e)));
            float acc = ld(cw + e * 4 + 0) * ld(tl + 0 * D + d);
            acc += ld(cw + e * 4 + 1) * ld(tl + 3 * D + d);
            acc += ld(cw + e * 4 + 2) * ld(tl + 6 * D + d);
            acc += ld(cw + e * 4 + 3) * nr;
            const float a = bfr(acc);
            const float ple = bfr(gv + bfr(a / (1.0f + expf(-a))));
            hr[e] = __float2bfloat16_rn(ld(hr + e) + ple);
            for (int t = 0; t < 8; t++) tl[t * D + d] = tl[(t + 1) * D + d];
            tl[8 * D + d] = __float2bfloat16_rn(nr);
            nrb[(size_t)r * SD + e] = __float2bfloat16_rn(nr);
        }
        __syncthreads();
    }
    if (!verify) for (int d = threadIdx.x; d < D; d += blockDim.x) for (int t = 0; t < 9; t++) tailg[t * SD + s * D + d] = tl[t * D + d];
}
extern "C" __global__ void ple_commit_b(bf16* __restrict__ tails, const bf16* __restrict__ nrb, const int* __restrict__ cseg) { PDL_ENTRY 
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= SD) return;
    const int r0 = cseg[3 * blockIdx.y], n = cseg[3 * blockIdx.y + 1], slot = cseg[3 * blockIdx.y + 2];
    bf16* tail = tails + (size_t)slot * 9 * SD;
    bf16 v[9];
    for (int t = 0; t < 9; t++) v[t] = tail[t * SD + e];
    for (int r = r0; r < r0 + n; r++) { for (int t = 0; t < 8; t++) v[t] = v[t + 1]; v[8] = nrb[(size_t)r * SD + e]; }
    for (int t = 0; t < 9; t++) tail[t * SD + e] = v[t];
}

// ---------------- head ----------------
extern "C" __global__ void gather_rows(const bf16* __restrict__ src, const int* __restrict__ idx, bf16* __restrict__ dst) { PDL_ENTRY 
    const int d = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (d < D) dst[(size_t)i * D + d] = src[(size_t)idx[i] * D + d];
}
extern "C" __global__ void __launch_bounds__(1024) argmax_b(float* __restrict__ lg, int V, int* __restrict__ out, float* __restrict__ margin_out) { PDL_ENTRY 
    float* l = lg + (size_t)blockIdx.x * V;
    float b1 = -INFINITY, b2 = -INFINITY; int i1 = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float x = bfr(l[i]); l[i] = x;
        if (x > b1) { b2 = b1; b1 = x; i1 = i; }
        else if (x > b2) { b2 = x; }
    }
    __shared__ float sv1[32], sv2[32]; __shared__ int si1[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ob1 = __shfl_xor_sync(0xffffffffu, b1, o);
        float ob2 = __shfl_xor_sync(0xffffffffu, b2, o);
        int oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) { b2 = fmaxf(b1, ob2); b1 = ob1; i1 = oi1; }
        else { b2 = fmaxf(b2, ob1); }
    }
    if ((threadIdx.x & 31) == 0) { sv1[threadIdx.x >> 5] = b1; sv2[threadIdx.x >> 5] = b2; si1[threadIdx.x >> 5] = i1; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m1 = sv1[0], m2 = sv2[0]; int id = si1[0];
        for (int w = 1; w < 32; w++) {
            float wb1 = sv1[w], wb2 = sv2[w]; int wi = si1[w];
            if (wb1 > m1 || (wb1 == m1 && wi < id)) { m2 = fmaxf(m1, wb2); m1 = wb1; id = wi; }
            else { m2 = fmaxf(m2, wb1); }
        }
        out[blockIdx.x] = id;
        if (margin_out) margin_out[blockIdx.x] = m1 - m2;
    }
}
// Vectorized uint4 (8 bf16/load) read-only argmax over BF16 logits (3x less logits DRAM traffic at C=64, bit-exact with bfr!)
extern "C" __global__ void __launch_bounds__(1024) argmax_b_bf16(const bf16* __restrict__ lg, int V, int* __restrict__ out, float* __restrict__ margin_out) { PDL_ENTRY
    const bf16* l = lg + (size_t)blockIdx.x * V;
    float b1 = -INFINITY, b2 = -INFINITY; int i1 = 0x7fffffff;
    auto push = [&](float x, int i) {
        if (x > b1) { b2 = b1; b1 = x; i1 = i; }
        else if (x > b2) { b2 = x; }
    };
    const int v8 = V & ~7;
    for (int i = threadIdx.x * 8; i < v8; i += blockDim.x * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(l + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        push(f0.x, i); push(f0.y, i + 1); push(f1.x, i + 2); push(f1.y, i + 3);
        push(f2.x, i + 4); push(f2.y, i + 5); push(f3.x, i + 6); push(f3.y, i + 7);
    }
    for (int i = v8 + threadIdx.x; i < V; i += blockDim.x) push(__bfloat162float(l[i]), i);
    __shared__ float sv1[32], sv2[32]; __shared__ int si1[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ob1 = __shfl_xor_sync(0xffffffffu, b1, o);
        float ob2 = __shfl_xor_sync(0xffffffffu, b2, o);
        int oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) { b2 = fmaxf(b1, ob2); b1 = ob1; i1 = oi1; }
        else { b2 = fmaxf(b2, ob1); }
    }
    if ((threadIdx.x & 31) == 0) { sv1[threadIdx.x >> 5] = b1; sv2[threadIdx.x >> 5] = b2; si1[threadIdx.x >> 5] = i1; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m1 = sv1[0], m2 = sv2[0]; int id = si1[0];
        for (int w = 1; w < 32; w++) {
            float wb1 = sv1[w], wb2 = sv2[w]; int wi = si1[w];
            if (wb1 > m1 || (wb1 == m1 && wi < id)) { m2 = fmaxf(m1, wb2); m1 = wb1; id = wi; }
            else { m2 = fmaxf(m2, wb1); }
        }
        out[blockIdx.x] = id;
        if (margin_out) margin_out[blockIdx.x] = m1 - m2;
    }
}

// ---------------- QSA (sparse attention selection for rows with end = pos+1 > 2051) ----------------
__device__ __forceinline__ float rope128(const float* xn, int d, int pos, const float* inv_freq) {
    if (d >= 64) return xn[d];
    const float ang = (float)pos * inv_freq[d & 31];
    const float c = cosf(ang), s = sinf(ang);
    return d < 32 ? xn[d] * c - xn[d + 32] * s : xn[d - 32] * s + xn[d] * c;
}
extern "C" __global__ void __launch_bounds__(128) qsa_prep_b(const float* __restrict__ iqk, const bf16* __restrict__ qln, const float* __restrict__ inv_freq,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, bf16* __restrict__ iq, bf16* __restrict__ ikc) { PDL_ENTRY 
    const int h = blockIdx.x, d = threadIdx.x, r = blockIdx.y, pos = rpos[r];
    __shared__ float xn[128];
    if (h == 4) { ikc[((size_t)rslot[r] * maxpos + pos) * 128 + d] = __float2bfloat16_rn(iqk[(size_t)r * 640 + 512 + d]); return; }
    const float x = bfr(iqk[(size_t)r * 640 + h * 128 + d]);
    const float ss = block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
    xn[d] = bfr(x * rinv * (1.0f + ld(qln + d)));
    __syncthreads();
    iq[(size_t)r * 512 + h * 128 + d] = __float2bfloat16_rn(rope128(xn, d, pos, inv_freq));
}
extern "C" __global__ void __launch_bounds__(128) qsa_pool_b(const bf16* __restrict__ ikc, const bf16* __restrict__ kln, const float* __restrict__ inv_freq,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, uint8_t* __restrict__ pooled) { PDL_ENTRY 
    const int r = blockIdx.x, d = threadIdx.x, pos = rpos[r];
    if ((pos & 3) != 3) return;
    const int b = pos >> 2;
    const bf16* k = ikc + ((size_t)rslot[r] * maxpos + 4 * b) * 128;
    float a = ld(k + d); a += ld(k + 128 + d); a += ld(k + 256 + d); a += ld(k + 384 + d);
    const float x = bfr(a / 4.0f);
    __shared__ float xn[128];
    const float ss = block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
    xn[d] = bfr(x * rinv * (1.0f + ld(kln + d)));
    __syncthreads();
    pooled[((size_t)rslot[r] * (maxpos / 4) + b) * 128 + d] = __nv_fp8_e4m3(rope128(xn, d, 4 * b, inv_freq)).__x;
}
// Non-negative QSA score -> monotonic IEEE-754 FP16 u16 key (2x smaller, 2-pass radix, fits 100% in GB10 L2!)
__device__ __forceinline__ uint16_t ord_key16(float f) {
    const __half h = __float2half_rn(fminf(fmaxf(f, 0.f), 65504.f));
    return *reinterpret_cast<const uint16_t*>(&h);
}
__device__ int block_scan(int f, int* tot) {
    __shared__ int ws[33];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const unsigned bal = __ballot_sync(0xffffffffu, f);
    const int pre = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) ws[w] = __popc(bal);
    __syncthreads();
    if (w == 0) {
        const int v = ws[lane]; int x = v;
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        ws[lane] = x - v;
        if (lane == 31) ws[32] = x;
    }
    __syncthreads();
    const int res = ws[w] + pre;
    *tot = ws[32];
    __syncthreads();
    return res;
}
__device__ __forceinline__ __nv_bfloat162 fp8x2_to_bf16x2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
    return __floats2bfloat162_rn(f.x, f.y);
}
__device__ __forceinline__ uint32_t block_scan_u32_256(uint32_t val, uint32_t* tot) {
    __shared__ uint32_t ws[9];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t x = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        const uint32_t v = lane < 8 ? ws[lane] : 0u;
        uint32_t s = v;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        if (lane < 8) ws[lane] = s - v;
        if (lane == 7) ws[8] = s;
    }
    __syncthreads();
    const uint32_t res = ws[w] + (x - val);
    *tot = ws[8];
    __syncthreads();
    return res;
}
// 256-thread (8-warp) private-bank 2-pass radix top-512: 6 CTAs/SM, ZERO cross-warp atomic contention, single-scan Pass 2!
__device__ __forceinline__ void qsa_radix_top512_256(const uint16_t* __restrict__ kr, int complete, int* __restrict__ sel_out) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    __shared__ int hist[8][256];
    __shared__ int wsum[8];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    if (t == 0) { s_prefix = 0u; s_need = 512; }
    __syncthreads();
    const int n8 = complete >> 3;
    const uint4* kr8 = reinterpret_cast<const uint4*>(kr);
    // Pass 0: high 8 bits (private per-warp histogram hist[w][256] -> ZERO cross-warp atomic stalls!)
    {
#pragma unroll
        for (int b = 0; b < 8; b++) hist[b][t] = 0;
        __syncthreads();
        for (int b8 = t; b8 < n8; b8 += 256) {
            const uint4 raw = __ldg(kr8 + b8);
            atomicAdd(&hist[w][(raw.x >> 8) & 255u], 1);
            atomicAdd(&hist[w][raw.x >> 24], 1);
            atomicAdd(&hist[w][(raw.y >> 8) & 255u], 1);
            atomicAdd(&hist[w][raw.y >> 24], 1);
            atomicAdd(&hist[w][(raw.z >> 8) & 255u], 1);
            atomicAdd(&hist[w][raw.z >> 24], 1);
            atomicAdd(&hist[w][(raw.w >> 8) & 255u], 1);
            atomicAdd(&hist[w][raw.w >> 24], 1);
        }
        for (int tb = (n8 << 3) + t; tb < complete; tb += 256) {
            atomicAdd(&hist[w][(kr[tb] >> 8) & 255u], 1);
        }
        __syncthreads();
        const int rbin = 255 - t;
        const int v = hist[0][rbin] + hist[1][rbin] + hist[2][rbin] + hist[3][rbin]
                    + hist[4][rbin] + hist[5][rbin] + hist[6][rbin] + hist[7][rbin];
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        if (w == 0) {
            int s = lane < 8 ? wsum[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
            if (lane < 8) wsum[lane] = s;
        }
        const int need = s_need;
        __syncthreads();
        const int prev_warps = w > 0 ? wsum[w - 1] : 0;
        const int incl = prev_warps + x;
        const int excl = incl - v;
        if (excl < need && incl >= need) {
            s_prefix = (uint32_t)rbin << 8;
            s_need = need - excl;
        }
        __syncthreads();
    }
    // Pass 1: low 8 bits (only ~2% of elements match prefix -> direct private-warp atomic, zero __match_any_sync!)
    {
        const uint32_t prefix = s_prefix;
#pragma unroll
        for (int b = 0; b < 8; b++) hist[b][t] = 0;
        __syncthreads();
        for (int b8 = t; b8 < n8; b8 += 256) {
            const uint4 raw = __ldg(kr8 + b8);
            const uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
            if ((w0 & 0xff00u) == prefix) atomicAdd(&hist[w][w0 & 255u], 1);
            if (((w0 >> 16) & 0xff00u) == prefix) atomicAdd(&hist[w][(w0 >> 16) & 255u], 1);
            if ((w1 & 0xff00u) == prefix) atomicAdd(&hist[w][w1 & 255u], 1);
            if (((w1 >> 16) & 0xff00u) == prefix) atomicAdd(&hist[w][(w1 >> 16) & 255u], 1);
            if ((w2 & 0xff00u) == prefix) atomicAdd(&hist[w][w2 & 255u], 1);
            if (((w2 >> 16) & 0xff00u) == prefix) atomicAdd(&hist[w][(w2 >> 16) & 255u], 1);
            if ((w3 & 0xff00u) == prefix) atomicAdd(&hist[w][w3 & 255u], 1);
            if (((w3 >> 16) & 0xff00u) == prefix) atomicAdd(&hist[w][(w3 >> 16) & 255u], 1);
        }
        for (int tb = (n8 << 3) + t; tb < complete; tb += 256) {
            const uint32_t vv = (uint32_t)kr[tb];
            if ((vv & 0xff00u) == prefix) atomicAdd(&hist[w][vv & 255u], 1);
        }
        __syncthreads();
        const int rbin = 255 - t;
        const int v = hist[0][rbin] + hist[1][rbin] + hist[2][rbin] + hist[3][rbin]
                    + hist[4][rbin] + hist[5][rbin] + hist[6][rbin] + hist[7][rbin];
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        if (w == 0) {
            int s = lane < 8 ? wsum[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
            if (lane < 8) wsum[lane] = s;
        }
        const int need = s_need;
        __syncthreads();
        const int prev_warps = w > 0 ? wsum[w - 1] : 0;
        const int incl = prev_warps + x;
        const int excl = incl - v;
        if (excl < need && incl >= need) {
            s_prefix = prefix | (uint32_t)rbin;
            s_need = need - excl;
        }
        __syncthreads();
    }
    // Pass 2: uint4 vectorized gather with packed single-scan (2048 blocks/iter, exact ascending order!)
    const uint16_t T = (uint16_t)s_prefix;
    const int need_eq = s_need;
    int eq_base = 0, out_base = 0;
    for (int b0 = 0; b0 < complete; b0 += 2048) {
        const int b_base = b0 + t * 8;
        uint32_t gt_m = 0u, eq_m = 0u;
        uint32_t my_gt = 0u, my_eq = 0u;
        if (b_base + 8 <= complete) {
            const uint4 raw = __ldg(kr8 + (b_base >> 3));
            const uint16_t vs[8] = {
                (uint16_t)(raw.x & 0xffffu), (uint16_t)(raw.x >> 16),
                (uint16_t)(raw.y & 0xffffu), (uint16_t)(raw.y >> 16),
                (uint16_t)(raw.z & 0xffffu), (uint16_t)(raw.z >> 16),
                (uint16_t)(raw.w & 0xffffu), (uint16_t)(raw.w >> 16)
            };
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if (vs[k] > T) { gt_m |= (1u << k); my_gt++; }
                else if (vs[k] == T) { eq_m |= (1u << k); my_eq++; }
            }
        } else {
            for (int k = 0; k < 8; k++) {
                const int b = b_base + k;
                if (b >= complete) break;
                const uint16_t vv = kr[b];
                if (vv > T) { gt_m |= (1u << k); my_gt++; }
                else if (vv == T) { eq_m |= (1u << k); my_eq++; }
            }
        }
        uint32_t tot_pk = 0u;
        const uint32_t pre_pk = block_scan_u32_256((my_gt << 16) | my_eq, &tot_pk);
        const int eq_r = (int)(pre_pk & 0xffffu), gt_r = (int)(pre_pk >> 16);
        const int tot_eq = (int)(tot_pk & 0xffffu), tot_gt = (int)(tot_pk >> 16);
        const int eq_avail_chunk = max(0, need_eq - eq_base);
        int wpos = out_base + gt_r + min(eq_r, eq_avail_chunk);
        int eq_rem = max(0, need_eq - (eq_base + eq_r));
        if (gt_m | (eq_rem > 0 ? eq_m : 0u)) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if (gt_m & (1u << k)) sel_out[wpos++] = b_base + k;
                else if ((eq_m & (1u << k)) && eq_rem > 0) { sel_out[wpos++] = b_base + k; eq_rem--; }
            }
        }
        eq_base += tot_eq;
        out_base += tot_gt + min(tot_eq, eq_avail_chunk);
        if (out_base >= 512) break;
    }
}
// Original 1024-thread radix top-512 (used by qsa_select_b fallback)
__device__ __forceinline__ void qsa_radix_top512(const uint16_t* __restrict__ kr, int complete, int* __restrict__ sel_out) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, hbank = w & 3;
    __shared__ int hist[4][256];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    if (t == 0) { s_prefix = 0u; s_need = 512; }
    __syncthreads();
    const int n4 = complete >> 2;
    const uint2* kr4 = reinterpret_cast<const uint2*>(kr);
    uint32_t mask = 0u;
    for (int pass = 0; pass < 2; pass++) {
        const int shift = 8 - 8 * pass;
        const uint32_t prefix = s_prefix;
        hist[t >> 8][t & 255] = 0;
        __syncthreads();
        for (int b0 = 0; b0 < n4; b0 += 1024) {
            const int b4 = b0 + t;
            const bool valid = (b4 < n4);
            const uint2 raw = valid ? __ldg(kr4 + b4) : make_uint2(0u, 0u);
            const uint32_t vs[4] = { raw.x & 0xffffu, raw.x >> 16, raw.y & 0xffffu, raw.y >> 16 };
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t v = vs[k];
                const bool ok = valid && ((v & mask) == prefix);
                const unsigned am = __ballot_sync(0xffffffffu, ok);
                if (ok) {
                    const uint32_t bin = (v >> shift) & 255u;
                    const unsigned mm = __match_any_sync(am, bin);
                    if ((__ffs(mm) - 1) == lane) atomicAdd(&hist[hbank][bin], __popc(mm));
                }
            }
        }
        const int tb = (n4 << 2) + t;
        if (tb < complete) {
            const uint32_t v = (uint32_t)kr[tb];
            if ((v & mask) == prefix) atomicAdd(&hist[0][(v >> shift) & 255u], 1);
        }
        __syncthreads();
        int rbin = 0, v = 0, x = 0;
        if (t < 256) {
            rbin = 255 - t;
            v = hist[0][rbin] + hist[1][rbin] + hist[2][rbin] + hist[3][rbin];
            x = v;
            for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
            if (lane == 31) wsum[w] = x;
        }
        __syncthreads();
        if (w == 0) {
            int s = lane < 8 ? wsum[lane] : 0;
            for (int o = 1; o < 8; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
            if (lane < 8) wsum[lane] = s;
        }
        const int need = s_need;
        __syncthreads();
        if (t < 256) {
            const int prev_warps = w > 0 ? wsum[w - 1] : 0;
            const int incl = prev_warps + x;
            const int excl = incl - v;
            if (excl < need && incl >= need) {
                s_prefix = prefix | ((uint32_t)rbin << shift);
                s_need = need - excl;
            }
        }
        __syncthreads();
        mask |= (0xffu << shift);
    }
    const uint16_t T = (uint16_t)s_prefix;
    const int need_eq = s_need;
    int eq_base = 0, out_base = 0;
    for (int b0 = 0; b0 < complete; b0 += 1024) {
        const int b = b0 + t;
        const uint16_t k = b < complete ? kr[b] : 0u;
        const int iseq = (b < complete && k == T) ? 1 : 0;
        int tot;
        const int eqr = block_scan(iseq, &tot);
        const int take = (b < complete) && (k > T || (iseq && eq_base + eqr < need_eq));
        eq_base += tot;
        int tot2;
        const int pos = block_scan(take, &tot2);
        if (take) sel_out[out_base + pos] = b;
        out_base += tot2;
    }
}
extern "C" __global__ void __launch_bounds__(1024) qsa_select_b(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq, const int* __restrict__ rpos,
        const int* __restrict__ rslot, int maxpos, uint16_t* __restrict__ keys, int* __restrict__ sel, int* __restrict__ ncomp) { PDL_ENTRY 
    const int r = blockIdx.x, t = threadIdx.x;
    const int end = rpos[r] + 1, complete = end >> 2;
    if (complete <= 512) { if (t == 0) ncomp[r] = 0; return; }
    if (t == 0) ncomp[r] = complete;
    __shared__ float q[512];
    for (int i = t; i < 512; i += 1024) q[i] = ld(iq + (size_t)r * 512 + i);
    __syncthreads();
    uint16_t* kr = keys + (size_t)r * (maxpos / 4);
    const uint8_t* pl = pooled + (size_t)rslot[r] * (maxpos / 4) * 128;
    const int lane = t & 31, w = t >> 5;
    for (int b = w; b < complete; b += 32) {
        const uint8_t* p = pl + (size_t)b * 128;
        float pv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) pv[j] = e4m3f(p[lane + 32 * j]);
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) a += pv[j] * q[h * 128 + lane + 32 * j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            s += fmaxf(a, 0.f);
        }
        if (lane == 0) kr[b] = ord_key16(s * 0.08838834764831845f);
    }
    __syncthreads();
    qsa_radix_top512(kr, complete, sel + r * 512);
}
__device__ __forceinline__ uint16_t bf16x2_to_fp8x2(uint32_t b2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2));
    return (uint16_t)__nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void qsa_cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(n) : "memory");
}
// Persistent-Q 64-row FP8 E4M3 Tensor-Core QSA scorer (XOR-swizzled 32 KiB sQ + double-buffered 16 KiB cp.async sP = 48 KiB SMEM, 2 CTAs/SM!)
// Quantizes iq ONCE per CTA instead of 1024x, loops over pooled tiles in chunks of 64 blocks. 100% bit-identical to qsa_score_tc_b!
// grid (nb_x, (sub_m + 63) / 64) x 128, dynamic smem 49152 B
extern "C" __global__ void __launch_bounds__(128, 2) qsa_score_tc_x(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq, const int* __restrict__ rpos,
        int slot, int maxpos, int r_off, int sub_m, uint16_t* __restrict__ keys) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* sQ = dsm;              // [4][64][128] = 32768 B (XOR-swizzled 16B chunks)
    uint8_t* sP = dsm + 32768;      // [2][64][128] = 16384 B (double-buffered cp.async, XOR-swizzled)
    const int lr0 = (int)blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r_last = r_off + min(sub_m - 1, lr0 + 63);
    const int max_c = (rpos[r_last] + 1) >> 2;
    const int b_start = (int)blockIdx.x * 64;
    if (max_c <= 512 || b_start >= max_c) return;
    const uint8_t* pl = pooled + (size_t)slot * (maxpos / 4) * 128;
    const int b_step = (int)gridDim.x * 64;

    auto stage_p = [&](int b0, int st) {
        const int cn = min(64, max_c - b0);
        uint8_t* dst_base = sP + st * 8192;
#pragma unroll
        for (int i = tid; i < 64 * 8; i += 128) {
            const int bb = i >> 3, c16 = i & 7;
            qsa_cp16(dst_base + bb * 128 + (c16 ^ (bb & 7)) * 16, pl + (size_t)(b0 + bb) * 128 + c16 * 16, bb < cn);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Prefetch first pooled tile into sP[0] while quantizing sQ (hides first L2 latency!)
    stage_p(b_start, 0);

    // Load & quantize 64 rows x 4 heads x 128 bf16 -> FP8 ONCE into XOR-swizzled sQ
    for (int h = 0; h < 4; h++) {
        uint8_t* qh = sQ + h * 8192;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int mr = i >> 4, ch8 = i & 15;
            const int c16 = ch8 >> 1, half = ch8 & 1;
            const int lr = lr0 + mr;
            uint2* dst = reinterpret_cast<uint2*>(qh + mr * 128 + (c16 ^ (mr & 7)) * 16 + half * 8);
            if (lr < sub_m) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(iq + (size_t)(r_off + lr) * 512 + h * 128 + ch8 * 8));
                uint2 out;
                out.x = (uint32_t)bf16x2_to_fp8x2(qv.x) | ((uint32_t)bf16x2_to_fp8x2(qv.y) << 16);
                out.y = (uint32_t)bf16x2_to_fp8x2(qv.z) | ((uint32_t)bf16x2_to_fp8x2(qv.w) << 16);
                *dst = out;
            } else {
                *dst = make_uint2(0u, 0u);
            }
        }
    }

    const size_t kstride = (size_t)(maxpos / 4);
    int st = 0;
#pragma unroll 1
    for (int b0 = b_start; b0 < max_c; b0 += b_step, st ^= 1) {
        const int b_next = b0 + b_step;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b_next < max_c) stage_p(b_next, st ^ 1);
        const uint8_t* pcur = sP + st * 8192;
#pragma unroll 1
        for (int nt = 0; nt < 2; nt++) {
            const int bb = warp * 16 + nt * 8 + g;
            const uint8_t* pr = pcur + bb * 128;
            uint32_t bp0[4], bp1[4];
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                bp0[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2) ^ g) * 16 + t4 * 4);
                bp1[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2 + 1) ^ g) * 16 + t4 * 4);
            }
            const int bc0 = b0 + warp * 16 + nt * 8 + 2 * t4;
#pragma unroll 1
            for (int mt = 0; mt < 4; mt++) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                const int roA = (mt * 16 + g) * 128;
                const int roB = roA + 8 * 128;
#pragma unroll 1
                for (int h = 0; h < 4; h++) {
                    const uint8_t* qA = sQ + h * 8192 + roA;
                    const uint8_t* qB = sQ + h * 8192 + roB;
                    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
                    for (int ks = 0; ks < 4; ks++) {
                        const int o0 = ((ks * 2) ^ g) * 16 + t4 * 4;
                        const int o1 = ((ks * 2 + 1) ^ g) * 16 + t4 * 4;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                                     : "r"(*reinterpret_cast<const uint32_t*>(qA + o0)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qB + o0)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qA + o1)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qB + o1)),
                                       "r"(bp0[ks]), "r"(bp1[ks]));
                    }
                    s0 += fmaxf(c0, 0.f); s1 += fmaxf(c1, 0.f);
                    s2 += fmaxf(c2, 0.f); s3 += fmaxf(c3, 0.f);
                }
                const int lrA = lr0 + mt * 16 + g, lrB = lrA + 8;
                if (lrA < sub_m) {
                    const int cA = (rpos[r_off + lrA] + 1) >> 2;
                    if (cA > 512) {
                        uint16_t* kr = keys + (size_t)lrA * kstride;
                        if (bc0 + 1 < cA) *reinterpret_cast<uint32_t*>(kr + bc0) = (uint32_t)ord_key16(s0 * 0.08838834764831845f) | ((uint32_t)ord_key16(s1 * 0.08838834764831845f) << 16);
                        else if (bc0 < cA) kr[bc0] = ord_key16(s0 * 0.08838834764831845f);
                    }
                }
                if (lrB < sub_m) {
                    const int cB = (rpos[r_off + lrB] + 1) >> 2;
                    if (cB > 512) {
                        uint16_t* kr = keys + (size_t)lrB * kstride;
                        if (bc0 + 1 < cB) *reinterpret_cast<uint32_t*>(kr + bc0) = (uint32_t)ord_key16(s2 * 0.08838834764831845f) | ((uint32_t)ord_key16(s3 * 0.08838834764831845f) << 16);
                        else if (bc0 < cB) kr[bc0] = ord_key16(s2 * 0.08838834764831845f);
                    }
                }
            }
        }
        if (b_next < max_c) __syncthreads();
    }
}
// FERRITE_QSA_XU=1 (opt-pre): qsa_score_tc_x with the head loop unrolled (4 independent mma chains in flight), same arithmetic
extern "C" __global__ void __launch_bounds__(128, 2) qsa_score_tc_xu(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq, const int* __restrict__ rpos,
        int slot, int maxpos, int r_off, int sub_m, uint16_t* __restrict__ keys) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* sQ = dsm;              // [4][64][128] = 32768 B (XOR-swizzled 16B chunks)
    uint8_t* sP = dsm + 32768;      // [2][64][128] = 16384 B (double-buffered cp.async, XOR-swizzled)
    const int lr0 = (int)blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r_last = r_off + min(sub_m - 1, lr0 + 63);
    const int max_c = (rpos[r_last] + 1) >> 2;
    const int b_start = (int)blockIdx.x * 64;
    if (max_c <= 512 || b_start >= max_c) return;
    const uint8_t* pl = pooled + (size_t)slot * (maxpos / 4) * 128;
    const int b_step = (int)gridDim.x * 64;

    auto stage_p = [&](int b0, int st) {
        const int cn = min(64, max_c - b0);
        uint8_t* dst_base = sP + st * 8192;
#pragma unroll
        for (int i = tid; i < 64 * 8; i += 128) {
            const int bb = i >> 3, c16 = i & 7;
            qsa_cp16(dst_base + bb * 128 + (c16 ^ (bb & 7)) * 16, pl + (size_t)(b0 + bb) * 128 + c16 * 16, bb < cn);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Prefetch first pooled tile into sP[0] while quantizing sQ (hides first L2 latency!)
    stage_p(b_start, 0);

    // Load & quantize 64 rows x 4 heads x 128 bf16 -> FP8 ONCE into XOR-swizzled sQ
    for (int h = 0; h < 4; h++) {
        uint8_t* qh = sQ + h * 8192;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int mr = i >> 4, ch8 = i & 15;
            const int c16 = ch8 >> 1, half = ch8 & 1;
            const int lr = lr0 + mr;
            uint2* dst = reinterpret_cast<uint2*>(qh + mr * 128 + (c16 ^ (mr & 7)) * 16 + half * 8);
            if (lr < sub_m) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(iq + (size_t)(r_off + lr) * 512 + h * 128 + ch8 * 8));
                uint2 out;
                out.x = (uint32_t)bf16x2_to_fp8x2(qv.x) | ((uint32_t)bf16x2_to_fp8x2(qv.y) << 16);
                out.y = (uint32_t)bf16x2_to_fp8x2(qv.z) | ((uint32_t)bf16x2_to_fp8x2(qv.w) << 16);
                *dst = out;
            } else {
                *dst = make_uint2(0u, 0u);
            }
        }
    }

    const size_t kstride = (size_t)(maxpos / 4);
    int st = 0;
#pragma unroll 1
    for (int b0 = b_start; b0 < max_c; b0 += b_step, st ^= 1) {
        const int b_next = b0 + b_step;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b_next < max_c) stage_p(b_next, st ^ 1);
        const uint8_t* pcur = sP + st * 8192;
#pragma unroll 1
        for (int nt = 0; nt < 2; nt++) {
            const int bb = warp * 16 + nt * 8 + g;
            const uint8_t* pr = pcur + bb * 128;
            uint32_t bp0[4], bp1[4];
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                bp0[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2) ^ g) * 16 + t4 * 4);
                bp1[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2 + 1) ^ g) * 16 + t4 * 4);
            }
            const int bc0 = b0 + warp * 16 + nt * 8 + 2 * t4;
#pragma unroll 2
            for (int mt = 0; mt < 4; mt++) {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                const int roA = (mt * 16 + g) * 128;
                const int roB = roA + 8 * 128;
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    const uint8_t* qA = sQ + h * 8192 + roA;
                    const uint8_t* qB = sQ + h * 8192 + roB;
                    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
                    for (int ks = 0; ks < 4; ks++) {
                        const int o0 = ((ks * 2) ^ g) * 16 + t4 * 4;
                        const int o1 = ((ks * 2 + 1) ^ g) * 16 + t4 * 4;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                                     : "r"(*reinterpret_cast<const uint32_t*>(qA + o0)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qB + o0)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qA + o1)),
                                       "r"(*reinterpret_cast<const uint32_t*>(qB + o1)),
                                       "r"(bp0[ks]), "r"(bp1[ks]));
                    }
                    s0 += fmaxf(c0, 0.f); s1 += fmaxf(c1, 0.f);
                    s2 += fmaxf(c2, 0.f); s3 += fmaxf(c3, 0.f);
                }
                const int lrA = lr0 + mt * 16 + g, lrB = lrA + 8;
                if (lrA < sub_m) {
                    const int cA = (rpos[r_off + lrA] + 1) >> 2;
                    if (cA > 512) {
                        uint16_t* kr = keys + (size_t)lrA * kstride;
                        if (bc0 + 1 < cA) *reinterpret_cast<uint32_t*>(kr + bc0) = (uint32_t)ord_key16(s0 * 0.08838834764831845f) | ((uint32_t)ord_key16(s1 * 0.08838834764831845f) << 16);
                        else if (bc0 < cA) kr[bc0] = ord_key16(s0 * 0.08838834764831845f);
                    }
                }
                if (lrB < sub_m) {
                    const int cB = (rpos[r_off + lrB] + 1) >> 2;
                    if (cB > 512) {
                        uint16_t* kr = keys + (size_t)lrB * kstride;
                        if (bc0 + 1 < cB) *reinterpret_cast<uint32_t*>(kr + bc0) = (uint32_t)ord_key16(s2 * 0.08838834764831845f) | ((uint32_t)ord_key16(s3 * 0.08838834764831845f) << 16);
                        else if (bc0 < cB) kr[bc0] = ord_key16(s2 * 0.08838834764831845f);
                    }
                }
            }
        }
        if (b_next < max_c) __syncthreads();
    }
}
// FERRITE_QSA_XR=1 (opt-pre): register-resident query fragments
extern "C" __global__ void __launch_bounds__(128, 2) qsa_score_tc_xr(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq, const int* __restrict__ rpos,
        int slot, int maxpos, int r_off, int sub_m, uint16_t* __restrict__ keys) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t dsm[];
    uint8_t* sQ = dsm;              // [4][64][128] = 32768 B (XOR-swizzled 16B chunks)
    uint8_t* sP = dsm + 32768;      // [2][64][128] = 16384 B (double-buffered cp.async, XOR-swizzled)
    const int lr0 = (int)blockIdx.y * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r_last = r_off + min(sub_m - 1, lr0 + 63);
    const int max_c = (rpos[r_last] + 1) >> 2;
    const int b_start = (int)blockIdx.x * 64;
    if (max_c <= 512 || b_start >= max_c) return;
    const uint8_t* pl = pooled + (size_t)slot * (maxpos / 4) * 128;
    const int b_step = (int)gridDim.x * 64;

    auto stage_p = [&](int b0, int st) {
        const int cn = min(64, max_c - b0);
        uint8_t* dst_base = sP + st * 8192;
#pragma unroll
        for (int i = tid; i < 64 * 8; i += 128) {
            const int bb = i >> 3, c16 = i & 7;
            qsa_cp16(dst_base + bb * 128 + (c16 ^ (bb & 7)) * 16, pl + (size_t)(b0 + bb) * 128 + c16 * 16, bb < cn);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Prefetch first pooled tile into sP[0] while quantizing sQ (hides first L2 latency!)
    stage_p(b_start, 0);

    // Load & quantize 64 rows x 4 heads x 128 bf16 -> FP8 ONCE into XOR-swizzled sQ
    for (int h = 0; h < 4; h++) {
        uint8_t* qh = sQ + h * 8192;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int mr = i >> 4, ch8 = i & 15;
            const int c16 = ch8 >> 1, half = ch8 & 1;
            const int lr = lr0 + mr;
            uint2* dst = reinterpret_cast<uint2*>(qh + mr * 128 + (c16 ^ (mr & 7)) * 16 + half * 8);
            if (lr < sub_m) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(iq + (size_t)(r_off + lr) * 512 + h * 128 + ch8 * 8));
                uint2 out;
                out.x = (uint32_t)bf16x2_to_fp8x2(qv.x) | ((uint32_t)bf16x2_to_fp8x2(qv.y) << 16);
                out.y = (uint32_t)bf16x2_to_fp8x2(qv.z) | ((uint32_t)bf16x2_to_fp8x2(qv.w) << 16);
                *dst = out;
            } else {
                *dst = make_uint2(0u, 0u);
            }
        }
    }

    const size_t kstride = (size_t)(maxpos / 4);
    __syncthreads();
    // FERRITE_QSA_XR (opt-pre): warp w owns query rows 16w..16w+15 and keeps their 4 heads x 128 FP8 A fragments in registers;
    // the pooled B fragments of a comp column are loaded once and reused for the 4 heads. Per (row, comp) the mma chain
    // (ks 0..3 per head, heads summed 0..3 after relu) is the one of qsa_score_tc_x, so the keys are bit-identical.
    uint32_t qa[4][4][4];
    {
        const int roA = (warp * 16 + g) * 128, roB = roA + 8 * 128;
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int o0 = ((ks * 2) ^ g) * 16 + t4 * 4, o1 = ((ks * 2 + 1) ^ g) * 16 + t4 * 4;
                qa[h][ks][0] = *reinterpret_cast<const uint32_t*>(sQ + h * 8192 + roA + o0);
                qa[h][ks][1] = *reinterpret_cast<const uint32_t*>(sQ + h * 8192 + roB + o0);
                qa[h][ks][2] = *reinterpret_cast<const uint32_t*>(sQ + h * 8192 + roA + o1);
                qa[h][ks][3] = *reinterpret_cast<const uint32_t*>(sQ + h * 8192 + roB + o1);
            }
    }
    const int lrA = lr0 + warp * 16 + g, lrB = lrA + 8;
    const int cA = lrA < sub_m ? ((rpos[r_off + lrA] + 1) >> 2) : 0;
    const int cB = lrB < sub_m ? ((rpos[r_off + lrB] + 1) >> 2) : 0;
    uint16_t* krA = keys + (size_t)lrA * kstride;
    uint16_t* krB = keys + (size_t)lrB * kstride;
    int st = 0;
#pragma unroll 1
    for (int b0 = b_start; b0 < max_c; b0 += b_step, st ^= 1) {
        const int b_next = b0 + b_step;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b_next < max_c) stage_p(b_next, st ^ 1);
        const uint8_t* pcur = sP + st * 8192;
#pragma unroll 2
        for (int nt = 0; nt < 8; nt++) {
            const uint8_t* pr = pcur + (nt * 8 + g) * 128;
            uint32_t bp0[4], bp1[4];
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                bp0[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2) ^ g) * 16 + t4 * 4);
                bp1[ks] = *reinterpret_cast<const uint32_t*>(pr + ((ks * 2 + 1) ^ g) * 16 + t4 * 4);
            }
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                                 : "r"(qa[h][ks][0]), "r"(qa[h][ks][1]), "r"(qa[h][ks][2]), "r"(qa[h][ks][3]),
                                   "r"(bp0[ks]), "r"(bp1[ks]));
                }
                s0 += fmaxf(c0, 0.f); s1 += fmaxf(c1, 0.f);
                s2 += fmaxf(c2, 0.f); s3 += fmaxf(c3, 0.f);
            }
            const int bc0 = b0 + nt * 8 + 2 * t4;
            if (cA > 512) {
                if (bc0 + 1 < cA) *reinterpret_cast<uint32_t*>(krA + bc0) = (uint32_t)ord_key16(s0 * 0.08838834764831845f) | ((uint32_t)ord_key16(s1 * 0.08838834764831845f) << 16);
                else if (bc0 < cA) krA[bc0] = ord_key16(s0 * 0.08838834764831845f);
            }
            if (cB > 512) {
                if (bc0 + 1 < cB) *reinterpret_cast<uint32_t*>(krB + bc0) = (uint32_t)ord_key16(s2 * 0.08838834764831845f) | ((uint32_t)ord_key16(s3 * 0.08838834764831845f) << 16);
                else if (bc0 < cB) krB[bc0] = ord_key16(s2 * 0.08838834764831845f);
            }
        }
        if (b_next < max_c) __syncthreads();
    }
}
// 128-row NATIVE FP8 E4M3 Tensor-Core QSA scorer (mma.m16n8k32 = 2x TC rate, ZERO pooled dequant, 8x less pooled traffic!)
// grid ((max_comp + 31) / 32, (sub_m + 127) / 128) x 128
extern "C" __global__ void __launch_bounds__(128, 4) qsa_score_tc_b(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq, const int* __restrict__ rpos,
        int slot, int maxpos, int r_off, int sub_m, uint16_t* __restrict__ keys) { PDL_ENTRY
    constexpr int PSTR = 144; // 16-byte aligned, conflict-free (36 banks % 32 = 4)
    __shared__ __align__(16) uint8_t sP[32 * PSTR];
    __shared__ __align__(16) uint8_t sQ[128 * PSTR];
    const int b0 = blockIdx.x * 32, lr0 = blockIdx.y * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r_last = r_off + min(sub_m - 1, lr0 + 127);
    const int max_c = (rpos[r_last] + 1) >> 2;
    if (max_c <= 512 || b0 >= max_c) return;
    const int cn = min(32, max_c - b0);
    const uint8_t* pl = pooled + (size_t)slot * (maxpos / 4) * 128;
    // Direct 16-byte coalesced FP8 copy: 32 blocks x 8 uint4 = 256 loads (2 per thread, ZERO dequant!)
    for (int i = tid; i < 32 * 8; i += 128) {
        const int bb = i >> 3, ch = i & 7;
        uint4* dst = reinterpret_cast<uint4*>(sP + bb * PSTR + ch * 16);
        if (bb < cn) *dst = __ldg(reinterpret_cast<const uint4*>(pl + (size_t)(b0 + bb) * 128 + ch * 16));
        else *dst = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const uint32_t* pr = reinterpret_cast<const uint32_t*>(sP + (warp * 8 + g) * PSTR);
    uint32_t bp0[4], bp1[4];
#pragma unroll
    for (int ks = 0; ks < 4; ks++) { bp0[ks] = pr[ks * 8 + t4]; bp1[ks] = pr[ks * 8 + 4 + t4]; }
    float s[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; mt++) { s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f; }
    for (int h = 0; h < 4; h++) {
        // Load & quantize 128 rows x 128 bf16 -> 128 x 128 FP8 E4M3 (16 uint2 writes per row = 2048 -> 16 per thread)
        for (int i = tid; i < 128 * 16; i += 128) {
            const int mr = i >> 4, ch = i & 15;
            const int lr = lr0 + mr;
            uint2* dst = reinterpret_cast<uint2*>(sQ + mr * PSTR + ch * 8);
            if (lr < sub_m) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(iq + (size_t)(r_off + lr) * 512 + h * 128 + ch * 8));
                uint2 out;
                out.x = (uint32_t)bf16x2_to_fp8x2(qv.x) | ((uint32_t)bf16x2_to_fp8x2(qv.y) << 16);
                out.y = (uint32_t)bf16x2_to_fp8x2(qv.z) | ((uint32_t)bf16x2_to_fp8x2(qv.w) << 16);
                *dst = out;
            } else {
                *dst = make_uint2(0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 8; mt++) {
            const uint32_t* qA = reinterpret_cast<const uint32_t*>(sQ + (mt * 16 + g) * PSTR);
            const uint32_t* qB = reinterpret_cast<const uint32_t*>(sQ + (mt * 16 + g + 8) * PSTR);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(qA[ks * 8 + t4]), "r"(qB[ks * 8 + t4]), "r"(qA[ks * 8 + 4 + t4]), "r"(qB[ks * 8 + 4 + t4]), "r"(bp0[ks]), "r"(bp1[ks]));
            }
            s[mt][0] += fmaxf(c[0], 0.f); s[mt][1] += fmaxf(c[1], 0.f);
            s[mt][2] += fmaxf(c[2], 0.f); s[mt][3] += fmaxf(c[3], 0.f);
        }
        __syncthreads();
    }
    const int bc0 = b0 + warp * 8 + 2 * t4;
#pragma unroll
    for (int mt = 0; mt < 8; mt++) {
        const int lrA = lr0 + mt * 16 + g, lrB = lrA + 8;
        if (lrA < sub_m) {
            const int cA = (rpos[r_off + lrA] + 1) >> 2;
            if (cA > 512) {
                uint16_t* krA = keys + (size_t)lrA * (maxpos / 4);
                if (bc0 + 1 < cA) *reinterpret_cast<uint32_t*>(krA + bc0) = (uint32_t)ord_key16(s[mt][0] * 0.08838834764831845f) | ((uint32_t)ord_key16(s[mt][1] * 0.08838834764831845f) << 16);
                else if (bc0 < cA) krA[bc0] = ord_key16(s[mt][0] * 0.08838834764831845f);
            }
        }
        if (lrB < sub_m) {
            const int cB = (rpos[r_off + lrB] + 1) >> 2;
            if (cB > 512) {
                uint16_t* krB = keys + (size_t)lrB * (maxpos / 4);
                if (bc0 + 1 < cB) *reinterpret_cast<uint32_t*>(krB + bc0) = (uint32_t)ord_key16(s[mt][2] * 0.08838834764831845f) | ((uint32_t)ord_key16(s[mt][3] * 0.08838834764831845f) << 16);
                else if (bc0 < cB) krB[bc0] = ord_key16(s[mt][2] * 0.08838834764831845f);
            }
        }
    }
}
// CUDA-graphable fixed-grid NATIVE FP8 E4M3 Tensor-Core QSA scorer for single-slot decode/verify (m <= 16, grid 48 x 128)!
extern "C" __global__ void __launch_bounds__(128) qsa_score_graph_b(const uint8_t* __restrict__ pooled, const bf16* __restrict__ iq,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, int m, uint16_t* __restrict__ keys) { PDL_ENTRY
    constexpr int PSTR = 144;
    __shared__ __align__(16) uint8_t sP[32 * PSTR];
    __shared__ __align__(16) uint8_t sQ[4][16 * PSTR];
    const int max_c = (rpos[m - 1] + 1) >> 2;
    if (max_c <= 512) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int slot = rslot[0];
    const uint8_t* pl = pooled + (size_t)slot * (maxpos / 4) * 128;
    // Load & quantize all 4 heads of iq[0..m-1] ONCE into SMEM (9.2 KB)
    for (int h = 0; h < 4; h++) {
        for (int i = tid; i < 16 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            uint2* dst = reinterpret_cast<uint2*>(sQ[h] + r * PSTR + ch * 8);
            if (r < m) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4*>(iq + (size_t)r * 512 + h * 128 + ch * 8));
                uint2 out;
                out.x = (uint32_t)bf16x2_to_fp8x2(qv.x) | ((uint32_t)bf16x2_to_fp8x2(qv.y) << 16);
                out.y = (uint32_t)bf16x2_to_fp8x2(qv.z) | ((uint32_t)bf16x2_to_fp8x2(qv.w) << 16);
                *dst = out;
            } else {
                *dst = make_uint2(0, 0);
            }
        }
    }
    const int cA = g < m ? ((rpos[g] + 1) >> 2) : 0;
    const int cB = (g + 8) < m ? ((rpos[g + 8] + 1) >> 2) : 0;
    uint16_t* krA = keys + (size_t)g * (maxpos / 4);
    uint16_t* krB = keys + (size_t)(g + 8) * (maxpos / 4);
    const uint32_t* pr = reinterpret_cast<const uint32_t*>(sP + (warp * 8 + g) * PSTR);
    for (int b0 = (int)blockIdx.x * 32; b0 < max_c; b0 += (int)gridDim.x * 32) {
        const int cn = min(32, max_c - b0);
        for (int i = tid; i < 32 * 8; i += 128) {
            const int bb = i >> 3, ch = i & 7;
            uint4* dst = reinterpret_cast<uint4*>(sP + bb * PSTR + ch * 16);
            if (bb < cn) *dst = __ldg(reinterpret_cast<const uint4*>(pl + (size_t)(b0 + bb) * 128 + ch * 16));
            else *dst = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        uint32_t bp0[4], bp1[4];
#pragma unroll
        for (int ks = 0; ks < 4; ks++) { bp0[ks] = pr[ks * 8 + t4]; bp1[ks] = pr[ks * 8 + 4 + t4]; }
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const uint32_t* qA = reinterpret_cast<const uint32_t*>(sQ[h] + g * PSTR);
            const uint32_t* qB = reinterpret_cast<const uint32_t*>(sQ[h] + (g + 8) * PSTR);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(qA[ks * 8 + t4]), "r"(qB[ks * 8 + t4]), "r"(qA[ks * 8 + 4 + t4]), "r"(qB[ks * 8 + 4 + t4]), "r"(bp0[ks]), "r"(bp1[ks]));
            }
            s[0] += fmaxf(c[0], 0.f); s[1] += fmaxf(c[1], 0.f);
            s[2] += fmaxf(c[2], 0.f); s[3] += fmaxf(c[3], 0.f);
        }
        const int bc0 = b0 + warp * 8 + 2 * t4;
        if (cA > 512) {
            if (bc0 + 1 < cA) *reinterpret_cast<uint32_t*>(krA + bc0) = (uint32_t)ord_key16(s[0] * 0.08838834764831845f) | ((uint32_t)ord_key16(s[1] * 0.08838834764831845f) << 16);
            else if (bc0 < cA) krA[bc0] = ord_key16(s[0] * 0.08838834764831845f);
        }
        if (cB > 512) {
            if (bc0 + 1 < cB) *reinterpret_cast<uint32_t*>(krB + bc0) = (uint32_t)ord_key16(s[2] * 0.08838834764831845f) | ((uint32_t)ord_key16(s[3] * 0.08838834764831845f) << 16);
            else if (bc0 < cB) krB[bc0] = ord_key16(s[2] * 0.08838834764831845f);
        }
        __syncthreads();
    }
}
// Companion 256-thread (8-warp private-bank) 2-pass radix selector after qsa_score_tc: grid sub_m x 256
extern "C" __global__ void __launch_bounds__(256, 4) qsa_topk512_256_b(const int* __restrict__ rpos, int maxpos, int r_off,
        const uint16_t* __restrict__ keys, int* __restrict__ sel, int* __restrict__ ncomp) { PDL_ENTRY
    const int lr = blockIdx.x, r = r_off + lr, t = threadIdx.x;
    const int end = rpos[r] + 1, complete = end >> 2;
    if (complete <= 512) { if (t == 0) ncomp[r] = 0; return; }
    if (t == 0) ncomp[r] = complete;
    __syncthreads();
    qsa_radix_top512_256(keys + (size_t)lr * (maxpos / 4), complete, sel + r * 512);
}
// Original 1024-thread radix selector (for exact A/B verification)
extern "C" __global__ void __launch_bounds__(1024) qsa_topk512_b(const int* __restrict__ rpos, int maxpos, int r_off,
        const uint16_t* __restrict__ keys, int* __restrict__ sel, int* __restrict__ ncomp) { PDL_ENTRY
    const int lr = blockIdx.x, r = r_off + lr, t = threadIdx.x;
    const int end = rpos[r] + 1, complete = end >> 2;
    if (complete <= 512) { if (t == 0) ncomp[r] = 0; return; }
    if (t == 0) ncomp[r] = complete;
    __syncthreads();
    qsa_radix_top512(keys + (size_t)lr * (maxpos / 4), complete, sel + r * 512);
}

extern "C" __global__ void splitk_reduce(const float* __restrict__ P, int ks, int M, int N, float* __restrict__ Y, int ldy, float scale) { PDL_ENTRY 
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    float a = P[i];
    for (int z = 1; z < ks; z++) a += P[(size_t)z * M * N + i];
    if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)(i / N) * (-ldy) + i % N] = __float2bfloat16_rn(a * scale);
    else Y[(size_t)(i / N) * ldy + i % N] = a * scale;
}
// Fused split-K reduce + hc_act_b for decode (N == HC_R == 256, optional inj N == 4):
// Eliminates all 81 hc_act_b launches AND all 80 hc.inject splitk_reduce launches (-161 launches/pass), 100% bit-exact!
extern "C" __global__ void __launch_bounds__(256) splitk_reduce_hc_act(
        const float* __restrict__ P_dn, int ks_dn, int M, bf16* __restrict__ act,
        const float* __restrict__ P_inj, int ks_inj, float* __restrict__ inj) { PDL_ENTRY
    const int r = blockIdx.x, i = threadIdx.x;
    if (r >= M) return;
    const int idx = r * HC_R + i;
    float a = P_dn[idx];
    for (int z = 1; z < ks_dn; z++) a += P_dn[(size_t)z * M * HC_R + idx];
    const float v = bfr(bfr(a) / 4.0f);
    act[idx] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
    if (inj && i < 4) {
        const int ii = r * 4 + i;
        float ai = P_inj[ii];
        for (int z = 1; z < ks_inj; z++) ai += P_inj[(size_t)z * M * 4 + ii];
        const float vi = bfr(bfr(ai) / 4.0f);
        inj[ii] = bfr(2.0f * bfr(sigm(vi)));
    }
}

// ---------------- MTP draft head ----------------
extern "C" __global__ void __launch_bounds__(1024) rmsnorm_rows(const bf16* __restrict__ x, int G, const bf16* __restrict__ w, bf16* __restrict__ out) { PDL_ENTRY 
    const bf16* xr = x + (size_t)blockIdx.x * G;
    float ss = 0.f;
    for (int i = threadIdx.x; i < G; i += blockDim.x) { float v = ld(xr + i); ss += v * v; }
    ss = block_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / G + 1e-6f);
    for (int i = threadIdx.x; i < G; i += blockDim.x) out[(size_t)blockIdx.x * G + i] = __float2bfloat16_rn(ld(xr + i) * rinv * (1.0f + ld(w + i)));
}
extern "C" __global__ void mtp_add_streams(const float* __restrict__ eo, const float* __restrict__ hsp, bf16* __restrict__ h) { PDL_ENTRY 
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= D) return;
    const float e = bfr(eo[(size_t)r * D + d]);
#pragma unroll
    for (int s = 0; s < S; s++) h[(size_t)r * SD + s * D + d] = __float2bfloat16_rn(e + bfr(hsp[((size_t)r * S + s) * D + d]));
}
extern "C" __global__ void gather_sd(const bf16* __restrict__ src, const int* __restrict__ idx, bf16* __restrict__ dst) { PDL_ENTRY 
    const int e = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (e < SD) dst[(size_t)i * SD + e] = src[(size_t)idx[i] * SD + e];
}
extern "C" __global__ void __launch_bounds__(256) bf16_tab_gemv(const MatTab* __restrict__ tab, int N, int K) { PDL_ENTRY 
    const MatTab t = tab[blockIdx.y];
    extern __shared__ bf16 xsb[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xsb[i] = t.x[i];
    __syncthreads();
    const bf16* W = reinterpret_cast<const bf16*>(t.codes);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane & 7, row = (blockIdx.x * 8 + warp) * 4 + (lane >> 3);
    float acc = 0.f;
    if (row < N) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
        for (int c = g; c < K / 8; c += 8) {
            uint4 w = __ldg(wr + c);
            const uint4 xv = *reinterpret_cast<const uint4*>(xsb + c * 8);
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w}, xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc = fmaf(__uint_as_float(ws[j] << 16), __uint_as_float(xw[j] << 16), acc);
                acc = fmaf(__uint_as_float(ws[j] & 0xffff0000u), __uint_as_float(xw[j] & 0xffff0000u), acc);
            }
        }
    }
    for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (row < N && g == 0) t.y[row] = acc;
}
extern "C" __global__ void __launch_bounds__(1024) argmax_p(const float* __restrict__ lg, int V, int* __restrict__ out, float* __restrict__ pout) { PDL_ENTRY 
    const float* l = lg + (size_t)blockIdx.x * V;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { const float x = bfr(l[i]); if (x > bv) { bv = x; bi = i; } }
    __shared__ float sv[32]; __shared__ int si[32]; __shared__ float best;
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0]; int i0 = si[0];
        for (int w = 1; w < 32; w++) if (sv[w] > b || (sv[w] == b && si[w] < i0)) { b = sv[w]; i0 = si[w]; }
        out[blockIdx.x] = i0; best = b;
    }
    __syncthreads();
    const float mx = best;
    float z = 0.f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) z += expf(bfr(l[i]) - mx);
    z = block_sum(z);
    if (threadIdx.x == 0) pout[blockIdx.x] = 1.0f / z;
}

// FERRITE_PLE_GPU: Qwen4 FP8 E4M3 PLE table: 128 shards x [1250028, 128] u8 (e4m3) * scalar weight_scale g -> bf16.
// tab = 128 device pointers; ids [M][16] global rows; emb [M][2048]. grid (16, M) x 128
extern "C" __global__ void __launch_bounds__(128) ple_gather_b(const unsigned long long* __restrict__ tab, const int* __restrict__ ids, float g, bf16* __restrict__ emb) { PDL_ENTRY
    const int hd = blockIdx.x, r = blockIdx.y, j = threadIdx.x;
    const int id = ids[r * 16 + hd], sh = id / PLE_SHARD_ROWS, row = id % PLE_SHARD_ROWS;
    const uint8_t* w = (const uint8_t*)tab[sh] + (size_t)row * PLE_HD;
    const float v = __fmul_rn(e4m3f(w[j]), g);
    emb[(size_t)r * D + hd * PLE_HD + j] = __float2bfloat16_rn(v);
}

// ---------------- FERRITE_ATTN_TC: GQA attention on tensor cores (8 Q heads per KV head) ----------------
#define ATK 32
#define KSTR 264
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// FERRITE_ATTN_CHUNK (host writes g_attn_chunk once at enable_batch): keys per split before the 16-split cap (default 512).
// The split depends on the key count n only (position), never on the rows of the pass.
__device__ int g_attn_chunk = 512;
__device__ __forceinline__ void attn_split(int n, int* nsplit, int* slen) {
    const int ch = g_attn_chunk;
    int ns = (n + ch - 1) / ch; if (ns > 16) ns = 16; if (ns < 1) ns = 1;
    *nsplit = ns; *slen = ((n + ns - 1) / ns + ATK - 1) / ATK * ATK;
}
extern "C" __global__ void __launch_bounds__(128) attn_tc_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel, const int* __restrict__ ncomp,
        float* __restrict__ part, float* __restrict__ ml) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[ATK * KSTR];
    __shared__ __align__(16) bf16 sV[ATK * KSTR];
    __shared__ float sS[16][ATK + 1];
    __shared__ __align__(16) bf16 sP[16][ATK + 8];
    __shared__ float sA[16];
    const int split = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    int nsplit, slen; attn_split(n, &nsplit, &slen);
    if (split >= nsplit) return;
    const int k0 = split * slen, k1 = min(n, k0 + slen);
    const int* sl = sel + (size_t)r * 512;
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    // Q fragments: rows 0..7 = the 8 Q heads of this KV head, rows 8..15 = 0
    uint32_t qa[16][4];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4]; qa[ks][2] = q0[ks * 8 + 4 + t4];
            qa[ks][1] = 0u; qa[ks][3] = 0u;
        }
    }
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    const int srow = tid >> 3, scol = (tid & 7) * 4;
    float m_run = -INFINITY, l_run = 0.f;
    for (int c0 = k0; c0 < k1; c0 += ATK) {
        const int cn = min(ATK, k1 - c0);
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < cn) {
                const int tt = c0 + kk;
                const int key = comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt;
                const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
                kv = __ldcg((const uint4*)(kc + off)); vv = __ldcg((const uint4*)(vc + off));
            }
            *(uint4*)(sK + kk * KSTR + pc * 8) = kv; *(uint4*)(sV + kk * KSTR + pc * 8) = vv;
        }
        __syncthreads();
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* kr = (const uint32_t*)(sK + (warp * 8 + g) * KSTR);
#pragma unroll
            for (int ks = 0; ks < 16; ks++) mma_bf16(c, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kr[ks * 8 + t4], kr[ks * 8 + 4 + t4]);
            const int col = warp * 8 + 2 * t4;
            sS[g][col] = c[0]; sS[g][col + 1] = c[1]; sS[g + 8][col] = c[2]; sS[g + 8][col + 1] = c[3];
        }
        __syncthreads();
        {
            float sv[4], mc = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; j++) { sv[j] = scol + j < cn ? sS[srow][scol + j] * 0.0625f : -INFINITY; mc = fmaxf(mc, sv[j]); }
            mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 4));
            const float mn = fmaxf(m_run, mc), alpha = expf(m_run - mn);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { const float p = expf(sv[j] - mn); ps += p; sP[srow][scol + j] = __float2bfloat16_rn(p); }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1); ps += __shfl_xor_sync(0xffffffffu, ps, 2); ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            l_run = l_run * alpha + ps; m_run = mn;
            if ((tid & 7) == 0) sA[srow] = alpha;
        }
        __syncthreads();
        {
            const float a0 = sA[g], a1 = sA[g + 8];
#pragma unroll
            for (int i = 0; i < 8; i++) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
#pragma unroll
            for (int ks = 0; ks < ATK / 16; ks++) {
                const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4], pa1 = *(const uint32_t*)&sP[g + 8][ks * 16 + 2 * t4];
                const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4], pa3 = *(const uint32_t*)&sP[g + 8][ks * 16 + 8 + 2 * t4];
                const unsigned short* v0 = (const unsigned short*)(sV + (ks * 16 + 2 * t4) * KSTR);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const int d = warp * 64 + nt * 8 + g;
                    const uint32_t b0 = (uint32_t)v0[d] | ((uint32_t)v0[KSTR + d] << 16);
                    const uint32_t b1 = (uint32_t)v0[8 * KSTR + d] | ((uint32_t)v0[9 * KSTR + d] << 16);
                    mma_bf16(o[nt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pb = (((size_t)r * 2 + kh) * 16 + split) * 16;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        *(float2*)(part + (pb + g) * 256 + d) = make_float2(o[nt][0], o[nt][1]);
        *(float2*)(part + (pb + g + 8) * 256 + d) = make_float2(o[nt][2], o[nt][3]);
    }
    if ((tid & 7) == 0) { ml[(pb + srow) * 2] = m_run; ml[(pb + srow) * 2 + 1] = l_run; }
}
extern "C" __global__ void __launch_bounds__(128) attn_tc_pf_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel, const int* __restrict__ ncomp,
        float* __restrict__ part, float* __restrict__ ml) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[ATK * KSTR];
    __shared__ __align__(16) bf16 sV[ATK * KSTR];
    __shared__ float sS[16][ATK + 1];
    __shared__ __align__(16) bf16 sP[16][ATK + 8];
    __shared__ float sA[16];
    const int split = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    int nsplit, slen; attn_split(n, &nsplit, &slen);
    if (split >= nsplit) return;
    const int k0 = split * slen, k1 = min(n, k0 + slen);
    const int* sl = sel + (size_t)r * 512;
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    // Q fragments: rows 0..7 = the 8 Q heads of this KV head, rows 8..15 = 0
    uint32_t qa[16][4];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4]; qa[ks][2] = q0[ks * 8 + 4 + t4];
            qa[ks][1] = 0u; qa[ks][3] = 0u;
        }
    }
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    const int srow = tid >> 3, scol = (tid & 7) * 4;
    float m_run = -INFINITY, l_run = 0.f;
    // opt-dec FERRITE_ATTN_PF: the next tile's K/V are loaded into registers while this tile computes (same arithmetic)
    uint4 rk[8], rv[8];
    auto ld_tile = [&](int c0) {
        const int cn = min(ATK, k1 - c0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + 128 * j, kk = i >> 5, pc = i & 31;
            rk[j] = make_uint4(0, 0, 0, 0); rv[j] = rk[j];
            if (kk < cn) {
                const int tt = c0 + kk;
                const int key = comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt;
                const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
                rk[j] = __ldcg((const uint4*)(kc + off)); rv[j] = __ldcg((const uint4*)(vc + off));
            }
        }
    };
    if (k0 < k1) ld_tile(k0);
    for (int c0 = k0; c0 < k1; c0 += ATK) {
        const int cn = min(ATK, k1 - c0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + 128 * j, kk = i >> 5, pc = i & 31;
            *(uint4*)(sK + kk * KSTR + pc * 8) = rk[j]; *(uint4*)(sV + kk * KSTR + pc * 8) = rv[j];
        }
        __syncthreads();
        if (c0 + ATK < k1) ld_tile(c0 + ATK);
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* kr = (const uint32_t*)(sK + (warp * 8 + g) * KSTR);
#pragma unroll
            for (int ks = 0; ks < 16; ks++) mma_bf16(c, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kr[ks * 8 + t4], kr[ks * 8 + 4 + t4]);
            const int col = warp * 8 + 2 * t4;
            sS[g][col] = c[0]; sS[g][col + 1] = c[1]; sS[g + 8][col] = c[2]; sS[g + 8][col + 1] = c[3];
        }
        __syncthreads();
        {
            float sv[4], mc = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; j++) { sv[j] = scol + j < cn ? sS[srow][scol + j] * 0.0625f : -INFINITY; mc = fmaxf(mc, sv[j]); }
            mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 4));
            const float mn = fmaxf(m_run, mc), alpha = expf(m_run - mn);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { const float p = expf(sv[j] - mn); ps += p; sP[srow][scol + j] = __float2bfloat16_rn(p); }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1); ps += __shfl_xor_sync(0xffffffffu, ps, 2); ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            l_run = l_run * alpha + ps; m_run = mn;
            if ((tid & 7) == 0) sA[srow] = alpha;
        }
        __syncthreads();
        {
            const float a0 = sA[g], a1 = sA[g + 8];
#pragma unroll
            for (int i = 0; i < 8; i++) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
#pragma unroll
            for (int ks = 0; ks < ATK / 16; ks++) {
                const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4], pa1 = *(const uint32_t*)&sP[g + 8][ks * 16 + 2 * t4];
                const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4], pa3 = *(const uint32_t*)&sP[g + 8][ks * 16 + 8 + 2 * t4];
                const unsigned short* v0 = (const unsigned short*)(sV + (ks * 16 + 2 * t4) * KSTR);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const int d = warp * 64 + nt * 8 + g;
                    const uint32_t b0 = (uint32_t)v0[d] | ((uint32_t)v0[KSTR + d] << 16);
                    const uint32_t b1 = (uint32_t)v0[8 * KSTR + d] | ((uint32_t)v0[9 * KSTR + d] << 16);
                    mma_bf16(o[nt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pb = (((size_t)r * 2 + kh) * 16 + split) * 16;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        *(float2*)(part + (pb + g) * 256 + d) = make_float2(o[nt][0], o[nt][1]);
        *(float2*)(part + (pb + g + 8) * 256 + d) = make_float2(o[nt][2], o[nt][3]);
    }
    if ((tid & 7) == 0) { ml[(pb + srow) * 2] = m_run; ml[(pb + srow) * 2 + 1] = l_run; }
}
extern "C" __global__ void __launch_bounds__(128) attn_tc_l2_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel, const int* __restrict__ ncomp,
        float* __restrict__ part, float* __restrict__ ml, int pfd) { PDL_LAUNCH;
    __shared__ __align__(16) bf16 sK[ATK * KSTR];
    __shared__ __align__(16) bf16 sV[ATK * KSTR];
    __shared__ float sS[16][ATK + 1];
    __shared__ __align__(16) bf16 sP[16][ATK + 8];
    __shared__ float sA[16];
    __shared__ int sSel[132];
    const int split = blockIdx.x, kh = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int pfx = pfd; pfd &= 255;
    // opt-fix FERRITE_ATTN_L2PF=D: the K/V lines of the next D tiles of this split are requested into L2 (bulk prefetch, no
    // registers / SMEM), D tiles ahead of the register prefetch. Without QSA compression (ncomp == null) the first D tiles are
    // requested before the PDL wait (rpos is host-uploaded meta; L2 is the coherence point, so the new rows' K/V written by
    // attn_prep are still seen). Same arithmetic as attn_tc_pf_b; rows 8..15 (zero Q rows) of part/ml are not stored.
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    auto l2_tile = [&](int c0, int k1_, int comp_, const int* sl_) {
        const int t = threadIdx.x;
        if (t < 2 * ATK) {
            const int kk = t >> 1, tt = c0 + kk;
            if (tt < k1_) {
                const int key = comp_ > 0 ? (tt < 2048 ? 4 * sl_[tt >> 2] + (tt & 3) : 4 * comp_ + tt - 2048) : tt;
                const bf16* src = ((t & 1) ? vc : kc) + ((size_t)key * 2 + blockIdx.y) * 256;
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(src) : "memory");
            }
        }
    };
    if (!ncomp) {
        int nsplit0, slen0; attn_split(end, &nsplit0, &slen0);
        if (blockIdx.x < nsplit0) {
            const int a0 = blockIdx.x * slen0, a1 = min(end, a0 + slen0);
            for (int d = 0; d < pfd && a0 + d * ATK < a1; d++) l2_tile(a0 + d * ATK, a1, 0, nullptr);
        }
    }
    PDL_WAIT;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    int nsplit, slen; attn_split(n, &nsplit, &slen);
    if (split >= nsplit) return;
    const int k0 = split * slen, k1 = min(n, k0 + slen);
    // bit 8 of pfd: the split's QSA block indices are staged in SMEM once (no dependent global index load per key)
    const int sb0 = k0 >> 2;
    const bool ssel = (pfx & 256) && comp > 0;
    const int* sl = ssel ? sSel - sb0 : sel + (size_t)r * 512;
    if (ssel) {
        const int nb = (min(k1, 2048) - k0 + 3) >> 2;
        for (int i = threadIdx.x; i < nb; i += 128) sSel[i] = sel[(size_t)r * 512 + sb0 + i];
        __syncthreads();
    }
    // (measured: L2 prefetch of gathered QSA keys after the wait is slower; only the uncompressed path prefetches)
    if (ncomp) pfd = 0;
    // Q fragments: rows 0..7 = the 8 Q heads of this KV head, rows 8..15 = 0
    uint32_t qa[16][4];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4]; qa[ks][2] = q0[ks * 8 + 4 + t4];
            qa[ks][1] = 0u; qa[ks][3] = 0u;
        }
    }
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    const int srow = tid >> 3, scol = (tid & 7) * 4;
    float m_run = -INFINITY, l_run = 0.f;
    // opt-dec FERRITE_ATTN_PF: the next tile's K/V are loaded into registers while this tile computes (same arithmetic)
    uint4 rk[8], rv[8];
    auto ld_tile = [&](int c0) {
        const int cn = min(ATK, k1 - c0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + 128 * j, kk = i >> 5, pc = i & 31;
            rk[j] = make_uint4(0, 0, 0, 0); rv[j] = rk[j];
            if (kk < cn) {
                const int tt = c0 + kk;
                const int key = comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt;
                const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
                rk[j] = __ldcg((const uint4*)(kc + off)); rv[j] = __ldcg((const uint4*)(vc + off));
            }
        }
    };
    if (k0 < k1) ld_tile(k0);
    for (int c0 = k0; c0 < k1; c0 += ATK) {
        const int cn = min(ATK, k1 - c0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int i = tid + 128 * j, kk = i >> 5, pc = i & 31;
            *(uint4*)(sK + kk * KSTR + pc * 8) = rk[j]; *(uint4*)(sV + kk * KSTR + pc * 8) = rv[j];
        }
        __syncthreads();
        if (c0 + ATK < k1) ld_tile(c0 + ATK);
        if (pfd > 0 && c0 + pfd * ATK < k1) l2_tile(c0 + pfd * ATK, k1, comp, sl);
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* kr = (const uint32_t*)(sK + (warp * 8 + g) * KSTR);
#pragma unroll
            for (int ks = 0; ks < 16; ks++) mma_bf16(c, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kr[ks * 8 + t4], kr[ks * 8 + 4 + t4]);
            const int col = warp * 8 + 2 * t4;
            sS[g][col] = c[0]; sS[g][col + 1] = c[1]; sS[g + 8][col] = c[2]; sS[g + 8][col + 1] = c[3];
        }
        __syncthreads();
        {
            float sv[4], mc = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; j++) { sv[j] = scol + j < cn ? sS[srow][scol + j] * 0.0625f : -INFINITY; mc = fmaxf(mc, sv[j]); }
            mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 4));
            const float mn = fmaxf(m_run, mc), alpha = expf(m_run - mn);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { const float p = expf(sv[j] - mn); ps += p; sP[srow][scol + j] = __float2bfloat16_rn(p); }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1); ps += __shfl_xor_sync(0xffffffffu, ps, 2); ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            l_run = l_run * alpha + ps; m_run = mn;
            if ((tid & 7) == 0) sA[srow] = alpha;
        }
        __syncthreads();
        {
            const float a0 = sA[g], a1 = sA[g + 8];
#pragma unroll
            for (int i = 0; i < 8; i++) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
#pragma unroll
            for (int ks = 0; ks < ATK / 16; ks++) {
                const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4], pa1 = *(const uint32_t*)&sP[g + 8][ks * 16 + 2 * t4];
                const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4], pa3 = *(const uint32_t*)&sP[g + 8][ks * 16 + 8 + 2 * t4];
                const unsigned short* v0 = (const unsigned short*)(sV + (ks * 16 + 2 * t4) * KSTR);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const int d = warp * 64 + nt * 8 + g;
                    const uint32_t b0 = (uint32_t)v0[d] | ((uint32_t)v0[KSTR + d] << 16);
                    const uint32_t b1 = (uint32_t)v0[8 * KSTR + d] | ((uint32_t)v0[9 * KSTR + d] << 16);
                    mma_bf16(o[nt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pb = (((size_t)r * 2 + kh) * 16 + split) * 16;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        *(float2*)(part + (pb + g) * 256 + d) = make_float2(o[nt][0], o[nt][1]);
    }
    if ((tid & 7) == 0 && srow < 8) { ml[(pb + srow) * 2] = m_run; ml[(pb + srow) * 2 + 1] = l_run; }
}
// Pipelined single-split prefill GQA attention (M >= 32):
// - cp.async overlaps sV load with QK MMA+softmax & next sK load with PV MMA!
// - XOR-swizzled 16KB sK + 16KB sV -> ZERO bank conflicts, ldmatrix.x2 / ldmatrix.x2.trans!
// - Compact qa[16][2] + o[8][2] + warp-reg softmax -> 33.5 KB SMEM -> 3 blocks/SM!
__device__ __forceinline__ void cp16_a(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(n) : "memory");
}
extern "C" __global__ void __launch_bounds__(128, 3) attn_tc_direct_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel,
        const int* __restrict__ ncomp, bf16* __restrict__ gated) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[ATK * 256];
    __shared__ __align__(16) bf16 sV[ATK * 256];
    __shared__ __align__(16) bf16 sP[8][ATK];
    __shared__ float sMax[8][4];
    __shared__ float sSum[8][4];
    const int kh = blockIdx.x, r = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    const int* sl = sel + (size_t)r * 512;
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    uint32_t qa[16][2];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4];
            qa[ks][1] = q0[ks * 8 + 4 + t4];
        }
    }
    float o[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = 0.f; o[i][1] = 0.f; }
    auto load_tile = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, n - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const int tt = c0 + kk;
            const int key = v ? (comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float m_run = -INFINITY, l_run = 0.f;
    if (n > 0) load_tile(sK, kc, 0);
    for (int c0 = 0; c0 < n; c0 += ATK) {
        const int cn = min(ATK, n - c0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap V load for c0 with QK MMA + softmax
        load_tile(sV, vc, c0);
        // QK MMA via ldmatrix.x2 (zero bank conflicts)
        float c0_ = 0.f, c1_ = 0.f;
        {
            const int krow = warp * 8 + (lane & 7);
            const int kswz = krow & 7;
            const int khalf = (lane >> 3) & 1;
            float z2 = 0.f, z3 = 0.f;
#pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                const int pc = ks * 2 + khalf;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ kswz)) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c0_), "+f"(c1_), "+f"(z2), "+f"(z3)
                             : "r"(qa[ks][0]), "r"(0u), "r"(qa[ks][1]), "r"(0u), "r"(kb0), "r"(kb1));
            }
        }
        // In-register warp-shuffle softmax (rows 0..7 only)
        const int col = warp * 8 + 2 * t4;
        const float sv0 = col < cn ? c0_ * 0.0625f : -INFINITY;
        const float sv1 = col + 1 < cn ? c1_ * 0.0625f : -INFINITY;
        float mc = fmaxf(sv0, sv1);
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        if (t4 == 0) sMax[g][warp] = mc;
        __syncthreads();
        mc = fmaxf(fmaxf(sMax[g][0], sMax[g][1]), fmaxf(sMax[g][2], sMax[g][3]));
        const float mn = fmaxf(m_run, mc), alpha = expf(m_run - mn);
        const float p0 = expf(sv0 - mn), p1 = expf(sv1 - mn);
        sP[g][col]     = __float2bfloat16_rn(p0);
        sP[g][col + 1] = __float2bfloat16_rn(p1);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (t4 == 0) sSum[g][warp] = ps;
        // Wait for sV arrival AND synchronize sP + sSum (also guarantees all warps finished reading sK)
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap next sK load with PV MMA
        if (c0 + ATK < n) load_tile(sK, kc, c0 + ATK);
        l_run = l_run * alpha + (sSum[g][0] + sSum[g][1] + sSum[g][2] + sSum[g][3]);
        m_run = mn;
#pragma unroll
        for (int i = 0; i < 8; i++) { o[i][0] *= alpha; o[i][1] *= alpha; }
#pragma unroll
        for (int ks = 0; ks < ATK / 16; ks++) {
            const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4];
            const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4];
            const int vrow = ks * 16 + (lane & 15);
            const int vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int pc = warp * 8 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                float z2 = 0.f, z3 = 0.f;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(z2), "+f"(z3)
                             : "r"(pa0), "r"(0u), "r"(pa2), "r"(0u), "r"(b0), "r"(b1));
            }
        }
    }
    const float inv_l = 1.0f / l_run;
    const int h = kh * ATTN_QPKV + g;
    const bf16* qgr = qg + (size_t)r * ATTN_QG + (size_t)h * 512 + 256;
    bf16* gtr = gated + (size_t)r * ATTN_QOUT + (size_t)h * 256;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        const float o0 = bfr(o[nt][0] * inv_l), o1 = bfr(o[nt][1] * inv_l);
        const float g0 = ld(qgr + d), g1 = ld(qgr + d + 1);
        gtr[d]     = __float2bfloat16_rn(o0 / (1.0f + expf(-g0)));
        gtr[d + 1] = __float2bfloat16_rn(o1 / (1.0f + expf(-g1)));
    }
}
// grid (16, M) x 256
extern "C" __global__ void __launch_bounds__(256) attn_tc_combine_b(const float* __restrict__ part, const float* __restrict__ ml, const bf16* __restrict__ qg,
        const int* __restrict__ rpos, const int* __restrict__ ncomp, bf16* __restrict__ gated) { PDL_ENTRY
    const int h = blockIdx.x, kh = h / ATTN_QPKV, hi = h % ATTN_QPKV, r = blockIdx.y, d = threadIdx.x;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    int nsplit, slen; attn_split(n, &nsplit, &slen);
    const size_t pb = ((size_t)r * 2 + kh) * 16;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, ml[((pb + s) * 16 + hi) * 2]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; s++) {
        const float w = expf(ml[((pb + s) * 16 + hi) * 2] - M);
        L += w * ml[((pb + s) * 16 + hi) * 2 + 1];
        o += w * part[((pb + s) * 16 + hi) * 256 + d];
    }
    o = bfr(o / L);
    const float gt = ld(qg + (size_t)r * ATTN_QG + h * 512 + 256 + d);
    gated[(size_t)r * ATTN_QOUT + h * 256 + d] = __float2bfloat16_rn(o / (1.0f + expf(-gt)));
}

// ---------------- FERRITE_GDN_SCAN: warp-parallel pre / split-j scan / warp-parallel post ----------------
// Warp-level gdn_pre_b: 1 warp (32 threads x 4 elems = 128 dims) per (hk, r), 4 warps/block -> ZERO __syncthreads!
// grid (4, M) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_pre_b(const bf16* __restrict__ act, const float* __restrict__ ba, const bf16* __restrict__ A_log,
        const bf16* __restrict__ dt_bias, float* __restrict__ qbuf, float* __restrict__ kbuf, float* __restrict__ gbuf, float* __restrict__ bbuf) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hk = blockIdx.x * 4 + warp, r = blockIdx.y;
    const bf16* a_ = act + (size_t)r * SD;
    const uint2 qr = *reinterpret_cast<const uint2*>(a_ + hk * 128 + lane * 4);
    const uint2 kr = *reinterpret_cast<const uint2*>(a_ + 2048 + hk * 128 + lane * 4);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.y));
    const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
    const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
    float qss = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
    float kss = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
    for (int o = 16; o > 0; o >>= 1) {
        qss += __shfl_xor_sync(0xffffffffu, qss, o);
        kss += __shfl_xor_sync(0xffffffffu, kss, o);
    }
    const float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
    const float ks = rsqrtf(kss + 1e-6f);
    *reinterpret_cast<float4*>(qbuf + (size_t)r * 2048 + hk * 128 + lane * 4) = make_float4(q0.x * qs, q0.y * qs, q1.x * qs, q1.y * qs);
    *reinterpret_cast<float4*>(kbuf + (size_t)r * 2048 + hk * 128 + lane * 4) = make_float4(k0.x * ks, k0.y * ks, k1.x * ks, k1.y * ks);
    if (lane < GDN_VPK) {
        const int hv = hk * GDN_VPK + lane;
        const float dtb = ld(dt_bias + hv), al = expf(ld(A_log + hv));
        const float b = bfr(ba[r * GDN_BA + hv]), a = bfr(ba[r * GDN_BA + GDN_NV + hv]);
        const float xa = a + dtb;
        const float sp = xa > 20.f ? xa : log1pf(expf(xa));
        gbuf[r * GDN_NV + hv] = expf(-al * sp);
        bbuf[r * GDN_NV + hv] = bfr(sigm(b));
    }
}
// Parallel 4-tap conv1d across all rows of all segments (for M >= 16): grid (SD/256, M) x 256
// Also updates cstate on the last row of each segment when !verify!
extern "C" __global__ void __launch_bounds__(256) gdn_conv_par_b(const bf16* __restrict__ P, bf16* __restrict__ cstate, const bf16* __restrict__ cw,
        bf16* __restrict__ act, const int* __restrict__ seg, int nseg, bf16* __restrict__ curb, int verify) { PDL_ENTRY
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= SD) return;
    int r0 = 0, r1 = 0, slot = 0;
    for (int s = 0; s < nseg; s++) {
        const int a = seg[3 * s], b = seg[3 * s + 1];
        if (r >= a && r < b) { r0 = a; r1 = b; slot = seg[3 * s + 2]; break; }
    }
    bf16* st = cstate + (size_t)slot * 3 * SD;
    const int d = r - r0;
    const bf16 b3 = P[(size_t)r * SD + c];
    const float x3 = __bfloat162float(b3);
    const float x2 = d >= 1 ? ld(P + (size_t)(r - 1) * SD + c) : ld(st + 2 * SD + c);
    const float x1 = d >= 2 ? ld(P + (size_t)(r - 2) * SD + c) : ld(st + (1 + d) * SD + c);
    const float x0 = d >= 3 ? ld(P + (size_t)(r - 3) * SD + c) : ld(st + d * SD + c);
    const float w0 = ld(cw + c * 4 + 0), w1 = ld(cw + c * 4 + 1), w2 = ld(cw + c * 4 + 2), w3 = ld(cw + c * 4 + 3);
    float acc = w0 * x0; acc += w1 * x1; acc += w2 * x2; acc += w3 * x3;
    act[(size_t)r * SD + c] = __float2bfloat16_rn(acc / (1.0f + expf(-acc)));
    if (curb) curb[(size_t)r * SD + c] = b3;
    if (!verify && r + 1 == r1) {
        st[c] = __float2bfloat16_rn(x1);
        st[SD + c] = __float2bfloat16_rn(x2);
        st[2 * SD + c] = __float2bfloat16_rn(x3);
    }
}
__device__ __forceinline__ float4 lds4v(const float* p) {
    float4 v; const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
    return v;
}
// 4-way split-j 1-warp gdn_scan_w32_b: grid (32, 4 * nseg) x 32 -> 128 blocks even for nseg=1, ZERO __syncthreads!
extern "C" __global__ void __launch_bounds__(32, 8) gdn_scan_w32_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, float* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    const int hv = blockIdx.x, hk = hv / GDN_VPK, lane = threadIdx.x;
    const int qtr = blockIdx.y & 3, si = blockIdx.y >> 2;
    const int j = qtr * 32 + lane;
    const int r0 = seg[3 * si], r1 = seg[3 * si + 1], slot = seg[3 * si + 2];
    __shared__ __align__(16) float qs[128];
    __shared__ __align__(16) float ks[128];
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[128];
#pragma unroll
    for (int i = 0; i < 128; i++) St[i] = Sg[i * 128];
    for (int r = r0; r < r1; r++) {
        *reinterpret_cast<float4*>(qs + lane * 4) = *reinterpret_cast<const float4*>(qbuf + (size_t)r * 2048 + hk * 128 + lane * 4);
        *reinterpret_cast<float4*>(ks + lane * 4) = *reinterpret_cast<const float4*>(kbuf + (size_t)r * 2048 + hk * 128 + lane * 4);
        const float g = gbuf[r * GDN_NV + hv], beta = bbuf[r * GDN_NV + hv];
        const float vj = ld(act + (size_t)r * SD + 4096 + hv * 128 + j);
        __syncwarp();
        float kvs = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 k4 = lds4v(ks + 4 * i4);
            St[4 * i4]     *= g; kvs = fmaf(St[4 * i4],     k4.x, kvs);
            St[4 * i4 + 1] *= g; kvs = fmaf(St[4 * i4 + 1], k4.y, kvs);
            St[4 * i4 + 2] *= g; kvs = fmaf(St[4 * i4 + 2], k4.z, kvs);
            St[4 * i4 + 3] *= g; kvs = fmaf(St[4 * i4 + 3], k4.w, kvs);
        }
        const float delta = (vj - kvs) * beta;
        float y = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 k4 = lds4v(ks + 4 * i4), q4 = lds4v(qs + 4 * i4);
            St[4 * i4]     = fmaf(k4.x, delta, St[4 * i4]);     y = fmaf(St[4 * i4],     q4.x, y);
            St[4 * i4 + 1] = fmaf(k4.y, delta, St[4 * i4 + 1]); y = fmaf(St[4 * i4 + 1], q4.y, y);
            St[4 * i4 + 2] = fmaf(k4.z, delta, St[4 * i4 + 2]); y = fmaf(St[4 * i4 + 2], q4.z, y);
            St[4 * i4 + 3] = fmaf(k4.w, delta, St[4 * i4 + 3]); y = fmaf(St[4 * i4 + 3], q4.w, y);
        }
        if (dbuf) dbuf[(size_t)r * GDN_VDIM + hv * 128 + j] = delta;
        ybuf[(size_t)r * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(y);
        __syncwarp();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 128; i++) Sg[i * 128] = St[i];
    }
}
// scan: grid (32, nseg) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_scan_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, float* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    const int hv = blockIdx.x, hk = hv / GDN_VPK, j = threadIdx.x;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    __shared__ __align__(16) float qs[2][128];
    __shared__ __align__(16) float ks[2][128];
    __shared__ float gb[2][2];
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[128];
#pragma unroll
    for (int i = 0; i < 128; i++) St[i] = Sg[i * 128];
    float vj = 0.f;
    if (r0 < r1) {
        qs[0][j] = qbuf[(size_t)r0 * 2048 + hk * 128 + j]; ks[0][j] = kbuf[(size_t)r0 * 2048 + hk * 128 + j];
        if (j == 0) { gb[0][0] = gbuf[r0 * GDN_NV + hv]; gb[0][1] = bbuf[r0 * GDN_NV + hv]; }
        vj = ld(act + (size_t)r0 * SD + 4096 + hv * 128 + j);
    }
    __syncthreads();
    int buf = 0;
    for (int r = r0; r < r1; r++) {
        float nq = 0.f, nk = 0.f, nv = 0.f, ng = 0.f, nb = 0.f;
        if (r + 1 < r1) {
            nq = qbuf[(size_t)(r + 1) * 2048 + hk * 128 + j]; nk = kbuf[(size_t)(r + 1) * 2048 + hk * 128 + j];
            nv = ld(act + (size_t)(r + 1) * SD + 4096 + hv * 128 + j);
            if (j == 0) { ng = gbuf[(r + 1) * GDN_NV + hv]; nb = bbuf[(r + 1) * GDN_NV + hv]; }
        }
        const float g = gb[buf][0], beta = gb[buf][1];
        const float* kp = ks[buf]; const float* qp = qs[buf];
        float kvs = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 k4 = lds4v(kp + 4 * i4);
            float s;
            s = St[4 * i4] * g; St[4 * i4] = s; kvs = fmaf(s, k4.x, kvs);
            s = St[4 * i4 + 1] * g; St[4 * i4 + 1] = s; kvs = fmaf(s, k4.y, kvs);
            s = St[4 * i4 + 2] * g; St[4 * i4 + 2] = s; kvs = fmaf(s, k4.z, kvs);
            s = St[4 * i4 + 3] * g; St[4 * i4 + 3] = s; kvs = fmaf(s, k4.w, kvs);
        }
        const float delta = (vj - kvs) * beta;
        float y = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 k4 = lds4v(kp + 4 * i4), q4 = lds4v(qp + 4 * i4);
            float s;
            s = fmaf(k4.x, delta, St[4 * i4]); St[4 * i4] = s; y = fmaf(s, q4.x, y);
            s = fmaf(k4.y, delta, St[4 * i4 + 1]); St[4 * i4 + 1] = s; y = fmaf(s, q4.y, y);
            s = fmaf(k4.z, delta, St[4 * i4 + 2]); St[4 * i4 + 2] = s; y = fmaf(s, q4.z, y);
            s = fmaf(k4.w, delta, St[4 * i4 + 3]); St[4 * i4 + 3] = s; y = fmaf(s, q4.w, y);
        }
        if (dbuf) dbuf[(size_t)r * GDN_VDIM + hv * 128 + j] = delta;
        ybuf[(size_t)r * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(y);
        buf ^= 1;
        qs[buf][j] = nq; ks[buf][j] = nk; vj = nv;
        if (j == 0) { gb[buf][0] = ng; gb[buf][1] = nb; }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 128; i++) Sg[i * 128] = St[i];
    }
}
// Warp-level gdn_post_b: 1 warp (32 threads x 4 elems = 128 dims) per (hv, r), 4 warps/block -> ZERO __syncthreads!
// grid (8, M) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_post_b(const bf16* __restrict__ ybuf, const bf16* __restrict__ z, const bf16* __restrict__ normw,
        bf16* __restrict__ gout) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hv = blockIdx.x * 4 + warp, r = blockIdx.y;
    const size_t off = (size_t)r * GDN_VDIM + hv * 128 + lane * 4;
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
        bfr(bfr(y0.x * rinv) * nw0.x) / (1.0f + __expf(-z0.x)),
        bfr(bfr(y0.y * rinv) * nw0.y) / (1.0f + __expf(-z0.y)));
    const __nv_bfloat162 o23 = __floats2bfloat162_rn(
        bfr(bfr(y1.x * rinv) * nw1.x) / (1.0f + __expf(-z1.x)),
        bfr(bfr(y1.y * rinv) * nw1.y) / (1.0f + __expf(-z1.y)));
    uint2 ov; ov.x = *reinterpret_cast<const uint32_t*>(&o01); ov.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(gout + off) = ov;
}
// commit2: grid (32, nseg) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_commit2_b(float* __restrict__ state, const float* __restrict__ gbuf, const float* __restrict__ dbuf,
        const float* __restrict__ kbuf, const int* __restrict__ cseg) { PDL_ENTRY
    const int hv = blockIdx.x, hk = hv / GDN_VPK, j = threadIdx.x;
    const int r0 = cseg[3 * blockIdx.y], n = cseg[3 * blockIdx.y + 1], slot = cseg[3 * blockIdx.y + 2];
    if (n == 0) return;
    __shared__ __align__(16) float ks[2][128];
    __shared__ float gs[2];
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[128];
#pragma unroll
    for (int i = 0; i < 128; i++) St[i] = Sg[i * 128];
    ks[0][j] = kbuf[(size_t)r0 * 2048 + hk * 128 + j];
    if (j == 0) gs[0] = gbuf[r0 * GDN_NV + hv];
    float dj = dbuf[(size_t)r0 * GDN_VDIM + hv * 128 + j];
    __syncthreads();
    int buf = 0;
    for (int r = r0; r < r0 + n; r++) {
        float nk = 0.f, nd = 0.f, ng = 0.f;
        if (r + 1 < r0 + n) { nk = kbuf[(size_t)(r + 1) * 2048 + hk * 128 + j]; nd = dbuf[(size_t)(r + 1) * GDN_VDIM + hv * 128 + j]; if (j == 0) ng = gbuf[(r + 1) * GDN_NV + hv]; }
        const float g = gs[buf];
        const float* kp = ks[buf];
#pragma unroll
        for (int i4 = 0; i4 < 32; i4++) {
            const float4 k4 = lds4v(kp + 4 * i4);
            float s;
            s = St[4 * i4] * g; St[4 * i4] = fmaf(k4.x, dj, s);
            s = St[4 * i4 + 1] * g; St[4 * i4 + 1] = fmaf(k4.y, dj, s);
            s = St[4 * i4 + 2] * g; St[4 * i4 + 2] = fmaf(k4.z, dj, s);
            s = St[4 * i4 + 3] * g; St[4 * i4 + 3] = fmaf(k4.w, dj, s);
        }
        buf ^= 1;
        ks[buf][j] = nk; dj = nd;
        if (j == 0) gs[buf] = ng;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 128; i++) Sg[i * 128] = St[i];
}
extern "C" __global__ void gdn_conv_commit2_b(bf16* __restrict__ cstate, const bf16* __restrict__ curb, const int* __restrict__ cseg) { PDL_ENTRY
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= SD) return;
    const int r0 = cseg[3 * blockIdx.y], n = cseg[3 * blockIdx.y + 1], slot = cseg[3 * blockIdx.y + 2];
    bf16* st = cstate + (size_t)slot * 3 * SD;
    bf16 x[3] = {st[c], st[SD + c], st[2 * SD + c]};
    const int rs = n > 3 ? r0 + n - 3 : r0;
    for (int r = rs; r < r0 + n; r++) { x[0] = x[1]; x[1] = x[2]; x[2] = curb[(size_t)r * SD + c]; }
    st[c] = x[0]; st[SD + c] = x[1]; st[2 * SD + c] = x[2];
}
extern "C" __global__ void hc_mix_p(const float* __restrict__ up, const bf16* __restrict__ normed, bf16* __restrict__ mixed) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= D) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) { acc += bfr(bfr(sigm(bfr(up[(size_t)r * SD + 4 * d + s]))) * ld(normed + (size_t)r * SD + s * D + d)); }
    mixed[(size_t)r * D + d] = __float2bfloat16_rn(acc / 4.0f);
}

template <typename ST> __device__ __forceinline__ float st_ld(const ST* p);
template <> __device__ __forceinline__ float st_ld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float st_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename ST> __device__ __forceinline__ void st_st(ST* p, float v);
template <> __device__ __forceinline__ void st_st<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void st_st<__half>(__half* p, float v) { *p = __float2half_rn(v); }
// FERRITE_GDN_ROWROUND: the value the state has after a store/load round trip. Applied after every token so that a row sees the
// same state whether the tokens before it were committed one pass at a time or sit earlier in the same pass.
template <typename ST> __device__ __forceinline__ float st_rt(float v);
template <> __device__ __forceinline__ float st_rt<float>(float v) { return v; }
template <> __device__ __forceinline__ float st_rt<__half>(float v) { return __half2float(__float2half_rn(v)); }

// ---------------- Fused all-layer GDN state & conv commit (0-spill 4-warp St[32], 128B coalesced!) ----------------
struct GdnCommitEnt { void* state; bf16* conv; int li; int pad; };
template <typename ST>
static __device__ __forceinline__ void gdn_commit_all_impl(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, const int* __restrict__ cseg, int rowround) {
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int qtr = blockIdx.y & 3, u = blockIdx.y >> 2;
    const int gi = u % n_gdn, si = u / n_gdn;
    const int r0 = cseg[3 * si], n = cseg[3 * si + 1], slot = cseg[3 * si + 2];
    if (n == 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = qtr * 32 + lane, k0 = warp * 32;
    const GdnCommitEnt ent = ents[gi];
    const size_t li = (size_t)ent.li, mmx = (size_t)mmax;
    const float* gbuf = gbuf_all + li * mmx * GDN_NV;
    const float* dbuf = dbuf_all + li * mmx * GDN_VDIM;
    const float* kbuf = kbuf_all + li * mmx * 2048;
    __shared__ __align__(16) float ks[128];
    ST* Sg = reinterpret_cast<ST*>(ent.state) + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[32];
#pragma unroll
    for (int i = 0; i < 32; i++) St[i] = st_ld(Sg + (k0 + i) * 128);
    for (int r = r0; r < r0 + n; r++) {
        ks[tid] = kbuf[(size_t)r * 2048 + hk * 128 + tid];
        const float g = gbuf[r * GDN_NV + hv];
        const float dj = dbuf[(size_t)r * GDN_VDIM + hv * 128 + j];
        __syncthreads();
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St[4 * i4]     = fmaf(k4.x, dj, St[4 * i4] * g);
            St[4 * i4 + 1] = fmaf(k4.y, dj, St[4 * i4 + 1] * g);
            St[4 * i4 + 2] = fmaf(k4.z, dj, St[4 * i4 + 2] * g);
            St[4 * i4 + 3] = fmaf(k4.w, dj, St[4 * i4 + 3] * g);
        }
        if (rowround && r + 1 < r0 + n) {
#pragma unroll
            for (int i = 0; i < 32; i++) St[i] = st_rt<ST>(St[i]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; i++) st_st(Sg + (k0 + i) * 128, St[i]);
}
// grid (32, 4 * n_gdn * ns) x 128
extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_all_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, const int* __restrict__ cseg, int rowround) { PDL_ENTRY
    gdn_commit_all_impl<float>(ents, n_gdn, gbuf_all, dbuf_all, kbuf_all, mmax, cseg, rowround);
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_all_h16_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, const int* __restrict__ cseg, int rowround) { PDL_ENTRY
    gdn_commit_all_impl<__half>(ents, n_gdn, gbuf_all, dbuf_all, kbuf_all, mmax, cseg, rowround);
}
// grid (SD/256, n_gdn * ns) x 256
extern "C" __global__ void __launch_bounds__(256) gdn_conv_commit_all_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const bf16* __restrict__ curb_all, int mmax, const int* __restrict__ cseg) { PDL_ENTRY
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= SD) return;
    const int gi = blockIdx.y % n_gdn, si = blockIdx.y / n_gdn;
    const int r0 = cseg[3 * si], n = cseg[3 * si + 1], slot = cseg[3 * si + 2];
    if (n == 0) return;
    const GdnCommitEnt ent = ents[gi];
    const bf16* curb = curb_all + (size_t)ent.li * (size_t)mmax * SD;
    bf16* st = ent.conv + (size_t)slot * 3 * SD;
    bf16 x[3] = {st[c], st[SD + c], st[2 * SD + c]};
    const int rs = n > 3 ? r0 + n - 3 : r0;
    for (int r = rs; r < r0 + n; r++) { x[0] = x[1]; x[1] = x[2]; x[2] = curb[(size_t)r * SD + c]; }
    st[c] = x[0]; st[SD + c] = x[1]; st[2 * SD + c] = x[2];
}

// Looped-core blend: h = saved + alpha * (h - saved) over [M][SD] bf16. grid (SD/256, M) x 256
extern "C" __global__ void loop_lerp_b(bf16* __restrict__ h, const bf16* __restrict__ saved, float alpha) { PDL_ENTRY
    const size_t i = (size_t)blockIdx.y * SD + blockIdx.x * 256 + threadIdx.x;
    const float a = ld(saved + i);
    h[i] = __float2bfloat16_rn(a + alpha * (ld(h + i) - a));
}

// ---------------- Exact GPU top-64 inside the pass (temp > 0 sampling), spread over all SMs ----------------
// 1) target_tk_hist    grid (32, N) x 256: histogram of (row max - logit) in 1/4-logit bins (bin 255 = everything further away).
// 2) target_tk_collect grid (32, N) x 256: B = first bin whose cumulative count reaches 64; every logit in bins <= B is a candidate
//    (a superset of the exact top-K, typically ~K..2K elements), appended to cand[N][TKF_CAP]. K = 64 (exact logits) or 256
//    (FP4-screened head: the candidates are re-scored exactly afterwards).
// 3) target_tk_rank    grid N x 1024: rank candidates by (value desc, id asc) -- the order target_topk64_p2 produces -- and write
//    the top 64. More than TKF_CAP candidates (flat / tied rows) writes out_ids[r*64] = -1: the host falls back to the 2-stage path.
// hist / cnt are zero at entry; target_tk_rank re-zeroes them for the next pass.
#define TKF_CAP 1024
__device__ __forceinline__ int tkf_bin(float mx, float v) { return (int)fminf((mx - v) * 4.0f, 255.0f); }
extern "C" __global__ void __launch_bounds__(256) target_tk_hist(const float* __restrict__ logits, int V, const int* __restrict__ amax, int* __restrict__ hist) { PDL_WAIT;
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* lg = logits + (size_t)r * V;
    const float mx = lg[amax[r]];
    const int chunk = (V + 31) / 32, i0 = ch * chunk, i1 = min(V, i0 + chunk);
    __shared__ int h[256];
    h[tid] = 0;
    __syncthreads();
    for (int i = i0 + tid; i < i1; i += 256) atomicAdd(&h[tkf_bin(mx, lg[i])], 1);
    __syncthreads();
    if (h[tid]) atomicAdd(&hist[r * 256 + tid], h[tid]);
}
extern "C" __global__ void __launch_bounds__(256) target_tk_collect(const float* __restrict__ logits, int V, const int* __restrict__ amax, const int* __restrict__ hist,
        int* __restrict__ cnt, float* __restrict__ cand_v, int* __restrict__ cand_i, int K) { PDL_WAIT;
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* lg = logits + (size_t)r * V;
    const float mx = lg[amax[r]];
    const int chunk = (V + 31) / 32, i0 = ch * chunk, i1 = min(V, i0 + chunk);
    __shared__ int h[256];
    __shared__ int bsel;
    h[tid] = hist[r * 256 + tid];
    if (tid == 0) bsel = 255;
    __syncthreads();
    int below = 0;
    for (int j = 0; j < tid; j++) below += h[j];
    if (below < K && below + h[tid] >= K) bsel = tid;
    __syncthreads();
    const int B = bsel;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = lg[i];
        if (tkf_bin(mx, v) <= B) {
            const int k = atomicAdd(&cnt[r], 1);
            if (k < TKF_CAP) { cand_v[(size_t)r * TKF_CAP + k] = v; cand_i[(size_t)r * TKF_CAP + k] = i; }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) target_tk_hist_bf16(const bf16* __restrict__ logits, int V, const int* __restrict__ amax, int* __restrict__ hist) { PDL_WAIT;
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const bf16* lg = logits + (size_t)r * V;
    const float mx = __bfloat162float(lg[amax[r]]);
    const int chunk = (V + 31) / 32, i0 = ch * chunk, i1 = min(V, i0 + chunk);
    __shared__ int h[256];
    h[tid] = 0;
    __syncthreads();
    int c255 = 0;
    auto acc = [&](float v) {
        const int b = tkf_bin(mx, v);
        if (b >= 255) c255++;
        else atomicAdd(&h[b], 1);
    };
    const int i0_8 = (i0 + 7) & ~7, i1_8 = i1 & ~7;
    for (int i = i0 + tid; i < min(i0_8, i1); i += 256) acc(__bfloat162float(lg[i]));
    for (int i = i0_8 + tid * 8; i < i1_8; i += 256 * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(lg + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        acc(f0.x); acc(f0.y); acc(f1.x); acc(f1.y);
        acc(f2.x); acc(f2.y); acc(f3.x); acc(f3.y);
    }
    for (int i = max(i1_8, i0) + tid; i < i1; i += 256) acc(__bfloat162float(lg[i]));
    if (c255) atomicAdd(&h[255], c255);
    __syncthreads();
    if (h[tid]) atomicAdd(&hist[r * 256 + tid], h[tid]);
}
extern "C" __global__ void __launch_bounds__(256) target_tk_collect_bf16(const bf16* __restrict__ logits, int V, const int* __restrict__ amax, const int* __restrict__ hist,
        int* __restrict__ cnt, float* __restrict__ cand_v, int* __restrict__ cand_i, int K) { PDL_WAIT;
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const bf16* lg = logits + (size_t)r * V;
    const float mx = __bfloat162float(lg[amax[r]]);
    const int chunk = (V + 31) / 32, i0 = ch * chunk, i1 = min(V, i0 + chunk);
    __shared__ int h[256];
    __shared__ int bsel;
    h[tid] = hist[r * 256 + tid];
    if (tid == 0) bsel = 255;
    __syncthreads();
    int below = 0;
    for (int j = 0; j < tid; j++) below += h[j];
    if (below < K && below + h[tid] >= K) bsel = tid;
    __syncthreads();
    const int B = bsel;
    auto chk = [&](float v, int idx) {
        if (tkf_bin(mx, v) <= B) {
            const int k = atomicAdd(&cnt[r], 1);
            if (k < TKF_CAP) { cand_v[(size_t)r * TKF_CAP + k] = v; cand_i[(size_t)r * TKF_CAP + k] = idx; }
        }
    };
    const int i0_8 = (i0 + 7) & ~7, i1_8 = i1 & ~7;
    for (int i = i0 + tid; i < min(i0_8, i1); i += 256) chk(__bfloat162float(lg[i]), i);
    for (int i = i0_8 + tid * 8; i < i1_8; i += 256 * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(lg + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        chk(f0.x, i); chk(f0.y, i + 1); chk(f1.x, i + 2); chk(f1.y, i + 3);
        chk(f2.x, i + 4); chk(f2.y, i + 5); chk(f3.x, i + 6); chk(f3.y, i + 7);
    }
    for (int i = max(i1_8, i0) + tid; i < i1; i += 256) chk(__bfloat162float(lg[i]), i);
}
extern "C" __global__ void __launch_bounds__(1024) target_tk_rank(int* __restrict__ cnt, const float* __restrict__ cand_v, const int* __restrict__ cand_i,
        int* __restrict__ hist, int* __restrict__ out_ids, float* __restrict__ out_vals, int K) { PDL_WAIT;
    const int r = blockIdx.x, tid = threadIdx.x;
    __shared__ float cv[TKF_CAP];
    __shared__ int ci[TKF_CAP];
    const int n = cnt[r];
    if (n <= TKF_CAP && tid < n) { cv[tid] = cand_v[(size_t)r * TKF_CAP + tid]; ci[tid] = cand_i[(size_t)r * TKF_CAP + tid]; }
    __syncthreads();
    if (tid < 256) hist[r * 256 + tid] = 0;
    if (tid == 0) cnt[r] = 0;
    if (n > TKF_CAP) { if (tid == 0) { out_ids[(size_t)r * K] = -1; out_ids[(size_t)r * K + 1] = n; } return; }
    if (tid < n) {
        const float v = cv[tid]; const int id = ci[tid];
        int rk = 0;
        for (int j = 0; j < n; j++) { const float o = cv[j]; rk += (o > v || (o == v && ci[j] < id)) ? 1 : 0; }
        if (rk < K) { out_ids[(size_t)r * K + rk] = id; out_vals[(size_t)r * K + rk] = v; }
    }
}

// ---------------- Exact GPU top-64 for fast temp > 0 sampling (2-stage parallel) ----------------
// Stage 1: grid (64, N) x 512 -> each thread scans <= 8 elements of V/64, outputs block's exact top-64
#define TK64_CH 64
#define TK64_K 64
extern "C" __global__ void __launch_bounds__(512) target_topk64_p1(const float* __restrict__ logits, int V,
        int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) { PDL_ENTRY
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const int chunk = (V + TK64_CH - 1) / TK64_CH;
    const int i0 = ch * chunk, i1 = min(V, i0 + chunk);
    const float* lg = logits + (size_t)r * V;
    float tv[8]; int ti[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = i0 + tid; i < i1; i += 512) {
        const float v = lg[i];
        if (v > tv[7]) {
            int pos = 7;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--;
            }
            tv[pos] = v; ti[pos] = i;
        }
    }
    __shared__ float rv[512];
    __shared__ int ri[512], rwho[512];
    int ptr = 0;
    const size_t ob = ((size_t)r * TK64_CH + ch) * TK64_K;
    for (int out_k = 0; out_k < TK64_K; out_k++) {
        rv[tid] = ptr < 8 ? tv[ptr] : -INFINITY;
        ri[tid] = ptr < 8 ? ti[ptr] : 0x7fffffff;
        rwho[tid] = tid;
        __syncthreads();
        for (int s = 256; s > 0; s >>= 1) {
            if (tid < s) {
                if (rv[tid + s] > rv[tid] || (rv[tid + s] == rv[tid] && ri[tid + s] < ri[tid])) {
                    rv[tid] = rv[tid + s]; ri[tid] = ri[tid + s]; rwho[tid] = rwho[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) { tmp_vals[ob + out_k] = rv[0]; tmp_ids[ob + out_k] = ri[0]; }
        if (tid == rwho[0]) ptr++;
        __syncthreads();
    }
}
// Stage 2: grid N x 512 -> each thread holds 8 of the 64*64 = 4096 candidates, outputs exact global top-64
extern "C" __global__ void __launch_bounds__(512) target_topk64_p2(const int* __restrict__ tmp_ids, const float* __restrict__ tmp_vals,
        int* __restrict__ out_ids, float* __restrict__ out_vals) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const int* si_g = tmp_ids + (size_t)r * (TK64_CH * TK64_K);
    const float* sv_g = tmp_vals + (size_t)r * (TK64_CH * TK64_K);
    float tv[8]; int ti[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int idx = tid + k * 512;
        const float v = sv_g[idx];
        const int id = si_g[idx];
        int pos = 7;
        while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && id < ti[pos - 1]))) {
            tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--;
        }
        tv[pos] = v; ti[pos] = id;
    }
    __shared__ float rv[512];
    __shared__ int ri[512], rwho[512];
    int ptr = 0;
    for (int out_k = 0; out_k < TK64_K; out_k++) {
        rv[tid] = ptr < 8 ? tv[ptr] : -INFINITY;
        ri[tid] = ptr < 8 ? ti[ptr] : 0x7fffffff;
        rwho[tid] = tid;
        __syncthreads();
        for (int s = 256; s > 0; s >>= 1) {
            if (tid < s) {
                if (rv[tid + s] > rv[tid] || (rv[tid + s] == rv[tid] && ri[tid + s] < ri[tid])) {
                    rv[tid] = rv[tid + s]; ri[tid] = ri[tid + s]; rwho[tid] = rwho[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) { out_vals[r * TK64_K + out_k] = rv[0]; out_ids[r * TK64_K + out_k] = ri[0]; }
        if (tid == rwho[0]) ptr++;
        __syncthreads();
    }
}

// ============================================================================================
// Chunkwise WY Parallel GDN Prefill (C=64, zero-bank-conflict Tensor-Core MMA, register-resident S)
// ============================================================================================
// Kernel 1: gdn_wy_prep_b — grid (32, nchunks) x 128, dyn smem = 47104 B (46 KB -> 2 blocks/SM!)
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_prep_b(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs) { PDL_ENTRY
    const int hv = blockIdx.x, hk = hv / GDN_VPK, ci = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r0 = chunks[4 * ci], cn = chunks[4 * ci + 1];
    constexpr int S128 = 136, S64 = 72, SL64 = 68;
    extern __shared__ uint8_t raw_sm[];
    // Compact 47104 B layout (2 blocks/SM!):
    // Phase 1: sK[0..17408), sQ/sL[17408..34816), sM[36864..46080), scalars[46080..47104)
    // Phase 2: sKT[0..18432), sVT[18432..36864), sM[36864..46080), scalars[46080..47104)
    bf16*  sK = reinterpret_cast<bf16*>(raw_sm);
    bf16*  sQ = sK + 64 * S128;
    bf16*  sM = reinterpret_cast<bf16*>(raw_sm + 36864);
    float* sgamma   = reinterpret_cast<float*>(raw_sm + 46080);
    float* sbeta    = sgamma + 64;
    float* sexp_g   = sbeta + 64;
    float* sexp_end = sexp_g + 64;

    for (int t = 0; t < 64; t++) {
        if (t < cn) {
            const int r = r0 + t;
            sK[t * S128 + tid] = __float2bfloat16_rn(kbuf[(size_t)r * 2048 + hk * 128 + tid]);
            sQ[t * S128 + tid] = __float2bfloat16_rn(qbuf[(size_t)r * 2048 + hk * 128 + tid]);
        } else {
            sK[t * S128 + tid] = __float2bfloat16_rn(0.f);
            sQ[t * S128 + tid] = __float2bfloat16_rn(0.f);
        }
    }
    if (tid == 0) {
        float acc = 0.f;
        for (int t = 0; t < 64; t++) {
            if (t < cn) {
                const float gv = fmaxf(gbuf[(r0 + t) * GDN_NV + hv], 1e-30f);
                acc += logf(gv);
                sgamma[t] = acc;
                sbeta[t] = bbuf[(r0 + t) * GDN_NV + hv];
            } else {
                sgamma[t] = acc;
                sbeta[t] = 0.f;
            }
        }
        wy_gs[(size_t)ci * GDN_NV + hv] = expf(acc);
    }
    __syncthreads();

    const float g_end = sgamma[cn - 1];
    if (tid < 64) {
        sexp_g[tid]   = tid < cn ? expf(sgamma[tid]) : 0.f;
        sexp_end[tid] = tid < cn ? expf(g_end - sgamma[tid]) : 0.f;
    }
    __syncthreads();

    const size_t ch_idx = (size_t)ci * GDN_NV + hv;
    for (int t = 0; t < 64; t++) {
        wy_Kdec[(ch_idx * 64 + t) * 128 + tid] = __float2bfloat16_rn(sexp_end[t] * ld(sK + t * S128 + tid));
        wy_Qs[(ch_idx * 64 + t) * 128 + tid]   = __float2bfloat16_rn(sexp_g[t] * ld(sQ + t * S128 + tid));
    }

    const int m0 = warp * 16;
    // Pass 1a: A = causal(Q @ K^T) -> write wy_A directly, then sQ is dead!
    for (int nt = 0; nt < 8; nt++) {
        const int n0 = nt * 8;
        float ca[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g) * S128);
        const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g + 8) * S128);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sK + (n0 + g) * S128);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            mma_bf16(ca, qr0[ks * 8 + t4], qr1[ks * 8 + t4], qr0[ks * 8 + 4 + t4], qr1[ks * 8 + 4 + t4], kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            const float gt = sgamma[row];
            for (int j = 0; j < 2; j++) {
                const int col = n0 + 2 * t4 + j;
                const float dec = (row < cn && col <= row) ? expf(gt - sgamma[col]) : 0.f;
                wy_A[(ch_idx * 64 + row) * 64 + col] = __float2bfloat16_rn(dec * ca[2 * h + j]);
            }
        }
    }
    __syncthreads();

    // Alias sL[64][68] f32 directly over dead sQ[64][136] bf16 (exact same 17408 B)!
    float* sL = reinterpret_cast<float*>(sQ);
    // Pass 1b: L = strictly-lower(beta * decay * (K @ K^T))
    for (int nt = 0; nt < 8; nt++) {
        const int n0 = nt * 8;
        float cl[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sK + (m0 + g) * S128);
        const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sK + (m0 + g + 8) * S128);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sK + (n0 + g) * S128);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            mma_bf16(cl, kr0[ks * 8 + t4], kr1[ks * 8 + t4], kr0[ks * 8 + 4 + t4], kr1[ks * 8 + 4 + t4], kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            const float gt = sgamma[row], bt = sbeta[row];
            for (int j = 0; j < 2; j++) {
                const int col = n0 + 2 * t4 + j;
                const float dec = (row < cn && col < row) ? expf(gt - sgamma[col]) : 0.f;
                sL[row * SL64 + col] = (row < cn && col < row) ? (bt * dec * cl[2 * h + j]) : 0.f;
            }
        }
    }
    __syncthreads();

    // Exact FP32 block-recursive inversion M = (I + L)^-1 in sL[64][SL64] (5 __syncthreads vs 126 serial!)
    if (tid < 64) sL[tid * SL64 + tid] = (tid < cn) ? 1.f : 0.f;
    __syncthreads();
    // Step 1: 4 warps independently invert four 16x16 diagonal blocks (zero cross-warp barriers!)
    {
        const int base = warp * 16;
        for (int dt = 1; dt < 16; dt++) {
            const int r = base + dt;
            float val = 0.f;
            if (r < cn && lane < dt) {
                val = -sL[r * SL64 + base + lane];
                for (int p = lane + 1; p < dt; p++)
                    val = fmaf(-sL[r * SL64 + base + p], sL[(base + p) * SL64 + base + lane], val);
            }
            __syncwarp();
            if (r < cn && lane < dt) sL[r * SL64 + base + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    // Reuse dead sK[0..17408) as FP32 scratch sT (at most 1024 floats = 4096 B)
    float* sT = reinterpret_cast<float*>(raw_sm);
    // Step 2a: T_10 = L_10 @ M_00 and T_32 = L_32 @ M_22 (two 16x16 lower-tri products in parallel)
    for (int idx = tid; idx < 512; idx += 128) {
        const int blk = idx >> 8, rem = idx & 255, dr = rem >> 4, dc = rem & 15;
        const int r0b = blk * 32 + 16, c0b = blk * 32;
        float acc = 0.f;
        if (r0b + dr < cn) {
            for (int k = dc; k < 16; k++) acc = fmaf(sL[(r0b + dr) * SL64 + c0b + k], sL[(c0b + k) * SL64 + c0b + dc], acc);
        }
        sT[idx] = acc;
    }
    __syncthreads();
    // Step 2b: M_10 = -M_11 @ T_10 and M_32 = -M_33 @ T_32
    for (int idx = tid; idx < 512; idx += 128) {
        const int blk = idx >> 8, rem = idx & 255, dr = rem >> 4, dc = rem & 15;
        const int r0b = blk * 32 + 16, c0b = blk * 32;
        float acc = 0.f;
        if (r0b + dr < cn) {
            for (int k = 0; k <= dr; k++) acc = fmaf(-sL[(r0b + dr) * SL64 + r0b + k], sT[blk * 256 + k * 16 + dc], acc);
        }
        sL[(r0b + dr) * SL64 + c0b + dc] = acc;
    }
    __syncthreads();
    // Step 3a: T_bot = L_bot @ M_top (32x32)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int dr = idx >> 5, dc = idx & 31;
        float acc = 0.f;
        if (32 + dr < cn) {
            for (int k = dc; k < 32; k++) acc = fmaf(sL[(32 + dr) * SL64 + k], sL[k * SL64 + dc], acc);
        }
        sT[idx] = acc;
    }
    __syncthreads();
    // Step 3b: M_bot = -M_bot_diag @ T_bot (32x32)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int dr = idx >> 5, dc = idx & 31;
        float acc = 0.f;
        if (32 + dr < cn) {
            for (int k = 0; k <= dr; k++) acc = fmaf(-sL[(32 + dr) * SL64 + 32 + k], sT[k * 32 + dc], acc);
        }
        sL[(32 + dr) * SL64 + dc] = acc;
    }
    __syncthreads();
    for (int i = tid; i < 64 * 64; i += 128) {
        const int r = i >> 6, c = i & 63;
        sM[r * S64 + c] = __float2bfloat16_rn(sL[r * SL64 + c]);
    }
    __syncthreads();
    // Phase 2: sKT[0..18432) and sVT[18432..36864) reuse sK+sL without touching sM[36864..46080)!
    bf16* sKT = reinterpret_cast<bf16*>(raw_sm);
    bf16* sVT = sKT + 128 * S64;
    for (int t = 0; t < 64; t++) {
        if (t < cn) {
            const float bt = sbeta[t];
            const float bg = bt * sexp_g[t];
            const int r = r0 + t;
            sKT[tid * S64 + t] = __float2bfloat16_rn(bg * kbuf[(size_t)r * 2048 + hk * 128 + tid]);
            sVT[tid * S64 + t] = __float2bfloat16_rn(bt * ld(act + (size_t)r * SD + 4096 + hv * 128 + tid));
        } else {
            sKT[tid * S64 + t] = __float2bfloat16_rn(0.f);
            sVT[tid * S64 + t] = __float2bfloat16_rn(0.f);
        }
    }
    __syncthreads();

    // W = M @ K_scaled [64, 128] bf16 and U = M @ V_scaled [64, 128] f32 via zero-conflict 32-bit MMA loads!
    for (int nt = 0; nt < 16; nt++) {
        const int d0 = nt * 8;
        float cw[4] = {0.f, 0.f, 0.f, 0.f};
        float cu[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(sM + (m0 + g) * S64);
        const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(sM + (m0 + g + 8) * S64);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sKT + (d0 + g) * S64);
        const uint32_t* vc  = reinterpret_cast<const uint32_t*>(sVT + (d0 + g) * S64);
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const uint32_t a0 = mr0[ks * 8 + t4], a1 = mr1[ks * 8 + t4];
            const uint32_t a2 = mr0[ks * 8 + 4 + t4], a3 = mr1[ks * 8 + 4 + t4];
            mma_bf16(cw, a0, a1, a2, a3, kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
            mma_bf16(cu, a0, a1, a2, a3, vc[ks * 8 + t4], vc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            for (int j = 0; j < 2; j++) {
                const int d = d0 + 2 * t4 + j;
                wy_W[(ch_idx * 64 + row) * 128 + d] = __float2bfloat16_rn(cw[2 * h + j]);
                wy_U[(ch_idx * 64 + row) * 128 + d] = __float2bfloat16_rn(cu[2 * h + j]);
            }
        }
    }
}

// Kernel 2: gdn_wy_recur_b — grid (32, 2 * nseg) x 128, smem = 45056 B (44 KB -> 2 blocks/SM!)
// State S[128][64] lives 100% in registers Sr[2][8][4] in exact MMA layout; zero bank conflicts via transposed SbT/DbT/KdT!
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_recur_b(
        const bf16* __restrict__ wy_W, const bf16* __restrict__ wy_U, const bf16* __restrict__ wy_A,
        const bf16* __restrict__ wy_Kdec, const bf16* __restrict__ wy_Qs, const float* __restrict__ wy_gs,
        const int* __restrict__ chunks, const int* __restrict__ seg_ch,
        float* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    const int hv = blockIdx.x;
    const int half = blockIdx.y & 1, si = blockIdx.y >> 1;
    const int v0 = half * 64;
    const int cb = seg_ch[3 * si], ce = seg_ch[3 * si + 1], slot = seg_ch[3 * si + 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int S128 = 136, S64 = 72;
    extern __shared__ uint8_t raw_sm[];
    // SbT[64][136] (17408B) + Xb[18432B] + DbT[64][72] (9216B) = 45056 B (44 KB!)
    bf16* SbT = reinterpret_cast<bf16*>(raw_sm);
    bf16* Xb  = SbT + 64 * S128;
    bf16* DbT = Xb + 128 * S64;

    // Load initial state slice S[0..127, v0..v0+63] DIRECTLY into registers Sr[2][8][4]!
    float* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + v0;
    float Sr[2][8][4];
#pragma unroll
    for (int rt = 0; rt < 2; rt++) {
        const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            Sr[rt][nt][0] = Sg[(sr0 + g) * 128 + c0 + 2 * t4];
            Sr[rt][nt][1] = Sg[(sr0 + g) * 128 + c0 + 2 * t4 + 1];
            Sr[rt][nt][2] = Sg[(sr0 + g + 8) * 128 + c0 + 2 * t4];
            Sr[rt][nt][3] = Sg[(sr0 + g + 8) * 128 + c0 + 2 * t4 + 1];
        }
    }

    const int m0 = warp * 16;
    for (int ci = cb; ci < ce; ci++) {
        const int r0 = chunks[4 * ci], cn = chunks[4 * ci + 1];
        const size_t ch_idx = (size_t)ci * GDN_NV + hv;
        // 1. Write transposed SbT[col][k] from registers Sr + load W[64][128] into Xb[64][S128]
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8 + 2 * t4;
                SbT[c0 * S128 + sr0 + g]           = __float2bfloat16_rn(Sr[rt][nt][0]);
                SbT[(c0 + 1) * S128 + sr0 + g]     = __float2bfloat16_rn(Sr[rt][nt][1]);
                SbT[c0 * S128 + sr0 + g + 8]       = __float2bfloat16_rn(Sr[rt][nt][2]);
                SbT[(c0 + 1) * S128 + sr0 + g + 8] = __float2bfloat16_rn(Sr[rt][nt][3]);
            }
        }
        const bf16* Wg = wy_W + ch_idx * 64 * 128;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            *reinterpret_cast<uint4*>(Xb + r * S128 + ch * 8) = *reinterpret_cast<const uint4*>(Wg + r * 128 + ch * 8);
        }
        __syncthreads();

        // 2. Delta = U - W @ S [64, 64] -> write dbuf (only if verify) & transposed DbT[col][row]
        const bf16* Ug = wy_U + ch_idx * 64 * 128 + v0;
        const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S128);
        const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S128);
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(SbT + (c0 + g) * S128);
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                mma_bf16(acc, wr0[ks * 8 + t4], wr1[ks * 8 + t4], wr0[ks * 8 + 4 + t4], wr1[ks * 8 + 4 + t4], sc[ks * 8 + t4], sc[ks * 8 + 4 + t4]);
            }
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                for (int j = 0; j < 2; j++) {
                    const int col = c0 + 2 * t4 + j;
                    const float dv = row < cn ? (ld(Ug + row * 128 + col) - acc[2 * h + j]) : 0.f;
                    DbT[col * S64 + row] = __float2bfloat16_rn(dv);
                    if (dbuf && row < cn) dbuf[(size_t)(r0 + row) * GDN_VDIM + hv * 128 + v0 + col] = dv;
                }
            }
        }
        __syncthreads();

        // 3a. Load Qs into Xb -> Y[nt][4] = Qs @ S
        const bf16* Qsg = wy_Qs + ch_idx * 64 * 128;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            *reinterpret_cast<uint4*>(Xb + r * S128 + ch * 8) = *reinterpret_cast<const uint4*>(Qsg + r * 128 + ch * 8);
        }
        __syncthreads();
        float Y[8][4];
        const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S128);
        const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S128);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            Y[nt][0] = Y[nt][1] = Y[nt][2] = Y[nt][3] = 0.f;
            const uint32_t* sc = reinterpret_cast<const uint32_t*>(SbT + (c0 + g) * S128);
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                mma_bf16(Y[nt], qr0[ks * 8 + t4], qr1[ks * 8 + t4], qr0[ks * 8 + 4 + t4], qr1[ks * 8 + 4 + t4], sc[ks * 8 + t4], sc[ks * 8 + 4 + t4]);
            }
        }
        __syncthreads();

        // 3b. Load A[64][64] into Xb (stride S64) -> Y += A @ Delta -> write ybuf
        const bf16* Ag = wy_A + ch_idx * 64 * 64;
        for (int i = tid; i < 64 * 8; i += 128) {
            const int r = i >> 3, ch = i & 7;
            *reinterpret_cast<uint4*>(Xb + r * S64 + ch * 8) = *reinterpret_cast<const uint4*>(Ag + r * 64 + ch * 8);
        }
        __syncthreads();
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S64);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S64);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            const uint32_t* dc = reinterpret_cast<const uint32_t*>(DbT + (c0 + g) * S64);
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                mma_bf16(Y[nt], ar0[ks * 8 + t4], ar1[ks * 8 + t4], ar0[ks * 8 + 4 + t4], ar1[ks * 8 + 4 + t4], dc[ks * 8 + t4], dc[ks * 8 + 4 + t4]);
            }
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                if (row < cn) {
                    ybuf[(size_t)(r0 + row) * GDN_VDIM + hv * 128 + v0 + c0 + 2 * t4]     = __float2bfloat16_rn(Y[nt][2 * h]);
                    ybuf[(size_t)(r0 + row) * GDN_VDIM + hv * 128 + v0 + c0 + 2 * t4 + 1] = __float2bfloat16_rn(Y[nt][2 * h + 1]);
                }
            }
        }
        __syncthreads();

        // 4. Load Kdec transposed into Xb[128][S64] -> Sr = gs * Sr + Kdec^T @ Delta directly in registers!
        const bf16* Kdg = wy_Kdec + ch_idx * 64 * 128;
        for (int t = 0; t < 64; t++) Xb[tid * S64 + t] = Kdg[t * 128 + tid];
        __syncthreads();
        const float gs = wy_gs[ch_idx];
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(Xb + (sr0 + g) * S64);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(Xb + (sr0 + g + 8) * S64);
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8;
                Sr[rt][nt][0] *= gs; Sr[rt][nt][1] *= gs; Sr[rt][nt][2] *= gs; Sr[rt][nt][3] *= gs;
                const uint32_t* dc = reinterpret_cast<const uint32_t*>(DbT + (c0 + g) * S64);
#pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    mma_bf16(Sr[rt][nt], kr0[ks * 8 + t4], kr1[ks * 8 + t4], kr0[ks * 8 + 4 + t4], kr1[ks * 8 + 4 + t4], dc[ks * 8 + t4], dc[ks * 8 + 4 + t4]);
                }
            }
        }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8;
                Sg[(sr0 + g) * 128 + c0 + 2 * t4]         = Sr[rt][nt][0];
                Sg[(sr0 + g) * 128 + c0 + 2 * t4 + 1]     = Sr[rt][nt][1];
                Sg[(sr0 + g + 8) * 128 + c0 + 2 * t4]     = Sr[rt][nt][2];
                Sg[(sr0 + g + 8) * 128 + c0 + 2 * t4 + 1] = Sr[rt][nt][3];
            }
        }
    }
}

// ============================================================================================
// FERRITE_GDN_FAST: glue-optimised copies of the WY kernels (the *_b originals above stay untouched)
// ============================================================================================
__device__ __forceinline__ uint32_t pk2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t sc2(uint32_t u, float e) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    return pk2(e * f.x, e * f.y);
}
__device__ __forceinline__ float conv_tap4(float x0, float x1, float x2, float x3, float w0, float w1, float w2, float w3) {
    float acc = w0 * x0; acc += w1 * x1; acc += w2 * x2; acc += w3 * x3;
    return acc / (1.0f + expf(-acc));
}
__device__ __forceinline__ void unpk4(uint2 u, float* f) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}
// pf-gdn FERRITE_GDN_CF: the depthwise conv evaluated inside the WY prep. Row r of the conv input is P[r] inside the segment
// and conv state row (r - sr0 + 3) before it (the same X = [st0, st1, st2, P...] window gdn_conv_par_f uses); the output is
// rounded to bf16 exactly where gdn_conv_par_f stores act, so prep sees the same values without act ever being stored.
__device__ __forceinline__ const bf16* cf_row(const bf16* __restrict__ P, const bf16* __restrict__ cst, int r, int sr0) {
    return r >= sr0 ? P + (size_t)r * SD : cst + (size_t)(r - sr0 + 3) * SD;
}
__device__ __forceinline__ float cf_rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void cf_w16(const bf16* __restrict__ cw, int c, float* w) {
    const uint4 wa = *reinterpret_cast<const uint4*>(cw + c * 4), wb = *reinterpret_cast<const uint4*>(cw + c * 4 + 8);
    unpk4(make_uint2(wa.x, wa.y), w); unpk4(make_uint2(wa.z, wa.w), w + 4); unpk4(make_uint2(wb.x, wb.y), w + 8); unpk4(make_uint2(wb.z, wb.w), w + 12);
}
// FERRITE_GDN_FAST glue-optimised copy (flags F in chunks[4*ci+3]; same math, same operation order per value)
// Kernel 1f: gdn_wy_prep_f — grid (32, nchunks) x 128, dyn smem = 47104 B (46 KB -> 2 blocks/SM!)
// CF: 0 = act holds the conv output; 1 = act is P (conv of q/k/v here); 2 = act holds the conv output of q/k only, v is
// convolved here from Pv; 3 = act holds the conv output of k only, q and v are convolved here from Pv
template <int CF = 0>
static __device__ __forceinline__ void wy_prep_body(const int ci,
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs,
        const bf16* __restrict__ cst = nullptr, const bf16* __restrict__ cw = nullptr, int sr0 = 0, const bf16* __restrict__ Pv = nullptr) {
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int r0 = chunks[4 * ci], cn = chunks[4 * ci + 1], F = chunks[4 * ci + 3];
    constexpr int S128 = 136, S64 = 72, SL64 = 68;
    extern __shared__ uint8_t raw_sm[];
    // Compact 47104 B layout (2 blocks/SM!):
    // Phase 1: sK[0..17408), sQ/sL[17408..34816), sM[36864..46080), scalars[46080..47104)
    // Phase 2: sKT[0..18432), sVT[18432..36864), sM[36864..46080), scalars[46080..47104)
    bf16*  sK = reinterpret_cast<bf16*>(raw_sm);
    bf16*  sQ = sK + 64 * S128;
    bf16*  sM = reinterpret_cast<bf16*>(raw_sm + 36864);
    float* sgamma   = reinterpret_cast<float*>(raw_sm + 46080);
    float* sbeta    = sgamma + 64;
    float* sexp_g   = sbeta + 64;
    float* sexp_end = sexp_g + 64;

    float* sks = reinterpret_cast<float*>(raw_sm + 34816);   // free gap in phase 1; moved to sexp_end before phase 2
    if (CF == 1 || CF == 3) {
        // act = conv(P) (act points at P here; CF 3: q from Pv, k = act as stored). Warp w owns rows 16w..16w+15 (a 3-row sliding window per lane); per row the
        // same lane layout, shuffle tree and stores as the F & 16 path below
        const int tw0 = warp * 16, cq = hk * 128 + lane * 4, ck = 2048 + hk * 128 + lane * 4;
        float wq[16], wk[16];
        cf_w16(cw, cq, wq); if (CF == 1) cf_w16(cw, ck, wk);
        uint2 qw_[19], kw_[19];
        const bf16* __restrict__ QS = CF == 1 ? act : Pv;
#pragma unroll
        for (int x = 0; x < 19; x++) {
            const int t = tw0 - 3 + x;
            if (t < cn) {
                qw_[x] = *reinterpret_cast<const uint2*>(cf_row(QS, cst, r0 + t, sr0) + cq);
                if (CF == 1) kw_[x] = *reinterpret_cast<const uint2*>(cf_row(act, cst, r0 + t, sr0) + ck);
                else kw_[x] = x >= 3 ? *reinterpret_cast<const uint2*>(act + (size_t)(r0 + t) * SD + ck) : make_uint2(0u, 0u);
            } else { qw_[x] = make_uint2(0u, 0u); kw_[x] = make_uint2(0u, 0u); }
        }
#pragma unroll
        for (int it = 0; it < 16; it++) {
            const int t = tw0 + it, j = lane;
            uint2 kq = make_uint2(0u, 0u), qq = make_uint2(0u, 0u);
            if (t < cn) {
                float x0[4], x1[4], x2[4], x3[4], qv[4], kv[4];
                unpk4(qw_[it], x0); unpk4(qw_[it + 1], x1); unpk4(qw_[it + 2], x2); unpk4(qw_[it + 3], x3);
#pragma unroll
                for (int e = 0; e < 4; e++) qv[e] = cf_rb(conv_tap4(x0[e], x1[e], x2[e], x3[e], wq[4 * e], wq[4 * e + 1], wq[4 * e + 2], wq[4 * e + 3]));
                if (CF == 1) {
                    unpk4(kw_[it], x0); unpk4(kw_[it + 1], x1); unpk4(kw_[it + 2], x2); unpk4(kw_[it + 3], x3);
#pragma unroll
                    for (int e = 0; e < 4; e++) kv[e] = cf_rb(conv_tap4(x0[e], x1[e], x2[e], x3[e], wk[4 * e], wk[4 * e + 1], wk[4 * e + 2], wk[4 * e + 3]));
                } else unpk4(kw_[it + 3], kv);
                const float2 q0 = make_float2(qv[0], qv[1]), q1 = make_float2(qv[2], qv[3]);
                const float2 k0 = make_float2(kv[0], kv[1]), k1 = make_float2(kv[2], kv[3]);
                float qss = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
                float kss = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
                for (int o = 16; o > 0; o >>= 1) {
                    qss += __shfl_xor_sync(0xffffffffu, qss, o);
                    kss += __shfl_xor_sync(0xffffffffu, kss, o);
                }
                const float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
                const float ks = rsqrtf(kss + 1e-6f);
                kq = make_uint2(pk2(k0.x * ks, k0.y * ks), pk2(k1.x * ks, k1.y * ks));
                qq = make_uint2(pk2(q0.x * qs, q0.y * qs), pk2(q1.x * qs, q1.y * qs));
                if (j == 0) sks[t] = ks;
            }
            *reinterpret_cast<uint2*>(sK + t * S128 + j * 4) = kq;
            *reinterpret_cast<uint2*>(sQ + t * S128 + j * 4) = qq;
        }
    } else if ((F & 16) && (F & 256)) {
        // FERRITE_GDN_FAST & 256 (opt-pre): the same as below, but all 16 rows' q/k words of this thread are loaded first
        // (32 independent loads in flight instead of 16 dependent rounds); identical arithmetic
        uint2 qr_[16], kr_[16];
#pragma unroll
        for (int it = 0; it < 16; it++) {
            const int i = tid + it * 128, t = i >> 5, j = i & 31;
            if (t < cn) {
                const bf16* a_ = act + (size_t)(r0 + t) * SD;
                qr_[it] = *reinterpret_cast<const uint2*>(a_ + hk * 128 + j * 4);
                kr_[it] = *reinterpret_cast<const uint2*>(a_ + 2048 + hk * 128 + j * 4);
            } else { qr_[it] = make_uint2(0u, 0u); kr_[it] = make_uint2(0u, 0u); }
        }
#pragma unroll
        for (int it = 0; it < 16; it++) {
            const int i = tid + it * 128, t = i >> 5, j = i & 31;
            uint2 kq = make_uint2(0u, 0u), qq = make_uint2(0u, 0u);
            if (t < cn) {
                const uint2 qr = qr_[it];
                const uint2 kr = kr_[it];
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.y));
                const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
                const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
                float qss = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
                float kss = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
                for (int o = 16; o > 0; o >>= 1) {
                    qss += __shfl_xor_sync(0xffffffffu, qss, o);
                    kss += __shfl_xor_sync(0xffffffffu, kss, o);
                }
                const float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
                const float ks = rsqrtf(kss + 1e-6f);
                kq = make_uint2(pk2(k0.x * ks, k0.y * ks), pk2(k1.x * ks, k1.y * ks));
                qq = make_uint2(pk2(q0.x * qs, q0.y * qs), pk2(q1.x * qs, q1.y * qs));
                if (j == 0) sks[t] = ks;
            }
            *reinterpret_cast<uint2*>(sK + t * S128 + j * 4) = kq;
            *reinterpret_cast<uint2*>(sQ + t * S128 + j * 4) = qq;
        }
    } else if (F & 16) {
        // gdn_pre_b fused in: one warp per row, same lane layout and shuffle tree, so q/k are the exact FP32 values gdn_pre_b stores
        for (int i = tid; i < 2048; i += 128) {
            const int t = i >> 5, j = i & 31;
            uint2 kq = make_uint2(0u, 0u), qq = make_uint2(0u, 0u);
            if (t < cn) {
                const bf16* a_ = act + (size_t)(r0 + t) * SD;
                const uint2 qr = *reinterpret_cast<const uint2*>(a_ + hk * 128 + j * 4);
                const uint2 kr = *reinterpret_cast<const uint2*>(a_ + 2048 + hk * 128 + j * 4);
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.x));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.y));
                const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
                const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
                float qss = q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y;
                float kss = k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y;
                for (int o = 16; o > 0; o >>= 1) {
                    qss += __shfl_xor_sync(0xffffffffu, qss, o);
                    kss += __shfl_xor_sync(0xffffffffu, kss, o);
                }
                const float qs = rsqrtf(qss + 1e-6f) * 0.08838834764831845f;
                const float ks = rsqrtf(kss + 1e-6f);
                kq = make_uint2(pk2(k0.x * ks, k0.y * ks), pk2(k1.x * ks, k1.y * ks));
                qq = make_uint2(pk2(q0.x * qs, q0.y * qs), pk2(q1.x * qs, q1.y * qs));
                if (j == 0) sks[t] = ks;
            }
            *reinterpret_cast<uint2*>(sK + t * S128 + j * 4) = kq;
            *reinterpret_cast<uint2*>(sQ + t * S128 + j * 4) = qq;
        }
    } else if (F & 2) {
        for (int i = tid; i < 2048; i += 128) {
            const int t = i >> 5, j = i & 31;
            uint2 kq = make_uint2(0u, 0u), qq = make_uint2(0u, 0u);
            if (t < cn) {
                const size_t o = (size_t)(r0 + t) * 2048 + hk * 128 + j * 4;
                const float4 k4 = *reinterpret_cast<const float4*>(kbuf + o);
                const float4 q4 = *reinterpret_cast<const float4*>(qbuf + o);
                kq = make_uint2(pk2(k4.x, k4.y), pk2(k4.z, k4.w));
                qq = make_uint2(pk2(q4.x, q4.y), pk2(q4.z, q4.w));
            }
            *reinterpret_cast<uint2*>(sK + t * S128 + j * 4) = kq;
            *reinterpret_cast<uint2*>(sQ + t * S128 + j * 4) = qq;
        }
    } else {
    for (int t = 0; t < 64; t++) {
        if (t < cn) {
            const int r = r0 + t;
            sK[t * S128 + tid] = __float2bfloat16_rn(kbuf[(size_t)r * 2048 + hk * 128 + tid]);
            sQ[t * S128 + tid] = __float2bfloat16_rn(qbuf[(size_t)r * 2048 + hk * 128 + tid]);
        } else {
            sK[t * S128 + tid] = __float2bfloat16_rn(0.f);
            sQ[t * S128 + tid] = __float2bfloat16_rn(0.f);
        }
    }
    }
    if (F & 1) {
        // 64 logf in parallel, then the same serial add chain (bit-identical to the single-thread loop)
        if (tid < 64) {
            const bool in = tid < cn;
            sexp_g[tid] = in ? logf(fmaxf(gbuf[(r0 + tid) * GDN_NV + hv], 1e-30f)) : 0.f;
            sbeta[tid] = in ? bbuf[(r0 + tid) * GDN_NV + hv] : 0.f;
        }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.f;
            for (int t = 0; t < 64; t++) {
                if (t < cn) acc += sexp_g[t];
                sgamma[t] = acc;
            }
            wy_gs[(size_t)ci * GDN_NV + hv] = expf(acc);
        }
    } else {
    if (tid == 0) {
        float acc = 0.f;
        for (int t = 0; t < 64; t++) {
            if (t < cn) {
                const float gv = fmaxf(gbuf[(r0 + t) * GDN_NV + hv], 1e-30f);
                acc += logf(gv);
                sgamma[t] = acc;
                sbeta[t] = bbuf[(r0 + t) * GDN_NV + hv];
            } else {
                sgamma[t] = acc;
                sbeta[t] = 0.f;
            }
        }
        wy_gs[(size_t)ci * GDN_NV + hv] = expf(acc);
    }
    }
    __syncthreads();

    const float g_end = sgamma[cn - 1];
    if (tid < 64) {
        sexp_g[tid]   = tid < cn ? expf(sgamma[tid]) : 0.f;
        sexp_end[tid] = tid < cn ? expf(g_end - sgamma[tid]) : 0.f;
    }
    __syncthreads();

    const size_t ch_idx = (size_t)ci * GDN_NV + hv;
    if (F & 2) {
        for (int i = tid; i < 1024; i += 128) {
            const int t = i >> 4, c = i & 15;
            const uint4 qr = *reinterpret_cast<const uint4*>(sQ + t * S128 + c * 8);
            const float e2 = sexp_g[t];
            *reinterpret_cast<uint4*>(wy_Qs + (ch_idx * 64 + t) * 128 + c * 8) = make_uint4(sc2(qr.x, e2), sc2(qr.y, e2), sc2(qr.z, e2), sc2(qr.w, e2));
            const uint4 kr = *reinterpret_cast<const uint4*>(sK + t * S128 + c * 8);
            const float e1 = sexp_end[t];
            *reinterpret_cast<uint4*>(wy_Kdec + (ch_idx * 64 + t) * 128 + c * 8) = make_uint4(sc2(kr.x, e1), sc2(kr.y, e1), sc2(kr.z, e1), sc2(kr.w, e1));
        }
    } else {
    for (int t = 0; t < 64; t++) {
            wy_Kdec[(ch_idx * 64 + t) * 128 + tid] = __float2bfloat16_rn(sexp_end[t] * ld(sK + t * S128 + tid));
            wy_Qs[(ch_idx * 64 + t) * 128 + tid]   = __float2bfloat16_rn(sexp_g[t] * ld(sQ + t * S128 + tid));
        }
    }

    const int m0 = warp * 16;
    if (F & 16) {
        __syncthreads();   // Kdec/Qs writers are done with sexp_end
        if (tid < 64) sexp_end[tid] = tid < cn ? sks[tid] : 0.f;
    }
    float* sL = reinterpret_cast<float*>(sQ);
    if (F & 4) {
        // Pass 1a+1b in one sweep: two independent mma chains interleaved, L kept in registers until sQ is dead
        float CL[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int n0 = nt * 8;
            float ca[4] = {0.f, 0.f, 0.f, 0.f};
            float cl[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g) * S128);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g + 8) * S128);
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sK + (m0 + g) * S128);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sK + (m0 + g + 8) * S128);
            const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sK + (n0 + g) * S128);
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                const uint32_t b0 = kc[ks * 8 + t4], b1 = kc[ks * 8 + 4 + t4];
                mma_bf16(ca, qr0[ks * 8 + t4], qr1[ks * 8 + t4], qr0[ks * 8 + 4 + t4], qr1[ks * 8 + 4 + t4], b0, b1);
                mma_bf16(cl, kr0[ks * 8 + t4], kr1[ks * 8 + t4], kr0[ks * 8 + 4 + t4], kr1[ks * 8 + 4 + t4], b0, b1);
            }
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                const float gt = sgamma[row];
                const int col = n0 + 2 * t4;
                const float d0 = (row < cn && col <= row) ? expf(gt - sgamma[col]) : 0.f;
                const float d1 = (row < cn && col + 1 <= row) ? expf(gt - sgamma[col + 1]) : 0.f;
                *reinterpret_cast<uint32_t*>(wy_A + (ch_idx * 64 + row) * 64 + col) = pk2(d0 * ca[2 * h], d1 * ca[2 * h + 1]);
            }
            CL[nt][0] = cl[0]; CL[nt][1] = cl[1]; CL[nt][2] = cl[2]; CL[nt][3] = cl[3];
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int n0 = nt * 8;
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                const float gt = sgamma[row], bt = sbeta[row];
                for (int j = 0; j < 2; j++) {
                    const int col = n0 + 2 * t4 + j;
                    const float dec = (row < cn && col < row) ? expf(gt - sgamma[col]) : 0.f;
                    sL[row * SL64 + col] = (row < cn && col < row) ? (bt * dec * CL[nt][2 * h + j]) : 0.f;
                }
            }
        }
        __syncthreads();
    } else {
    // Pass 1a: A = causal(Q @ K^T) -> write wy_A directly, then sQ is dead!
    for (int nt = 0; nt < 8; nt++) {
        const int n0 = nt * 8;
        float ca[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g) * S128);
        const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sQ + (m0 + g + 8) * S128);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sK + (n0 + g) * S128);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            mma_bf16(ca, qr0[ks * 8 + t4], qr1[ks * 8 + t4], qr0[ks * 8 + 4 + t4], qr1[ks * 8 + 4 + t4], kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            const float gt = sgamma[row];
            for (int j = 0; j < 2; j++) {
                const int col = n0 + 2 * t4 + j;
                const float dec = (row < cn && col <= row) ? expf(gt - sgamma[col]) : 0.f;
                wy_A[(ch_idx * 64 + row) * 64 + col] = __float2bfloat16_rn(dec * ca[2 * h + j]);
            }
        }
    }
    __syncthreads();

    // Alias sL[64][68] f32 directly over dead sQ[64][136] bf16 (exact same 17408 B)!
    // Pass 1b: L = strictly-lower(beta * decay * (K @ K^T))
    for (int nt = 0; nt < 8; nt++) {
        const int n0 = nt * 8;
        float cl[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sK + (m0 + g) * S128);
        const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sK + (m0 + g + 8) * S128);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sK + (n0 + g) * S128);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            mma_bf16(cl, kr0[ks * 8 + t4], kr1[ks * 8 + t4], kr0[ks * 8 + 4 + t4], kr1[ks * 8 + 4 + t4], kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            const float gt = sgamma[row], bt = sbeta[row];
            for (int j = 0; j < 2; j++) {
                const int col = n0 + 2 * t4 + j;
                const float dec = (row < cn && col < row) ? expf(gt - sgamma[col]) : 0.f;
                sL[row * SL64 + col] = (row < cn && col < row) ? (bt * dec * cl[2 * h + j]) : 0.f;
            }
        }
    }
    __syncthreads();

    }

    // Exact FP32 block-recursive inversion M = (I + L)^-1 in sL[64][SL64] (5 __syncthreads vs 126 serial!)
    if (tid < 64) sL[tid * SL64 + tid] = (tid < cn) ? 1.f : 0.f;
    __syncthreads();
    // Step 1: 4 warps independently invert four 16x16 diagonal blocks (zero cross-warp barriers!)
    {
        const int base = warp * 16;
        for (int dt = 1; dt < 16; dt++) {
            const int r = base + dt;
            float val = 0.f;
            if (r < cn && lane < dt) {
                val = -sL[r * SL64 + base + lane];
                for (int p = lane + 1; p < dt; p++)
                    val = fmaf(-sL[r * SL64 + base + p], sL[(base + p) * SL64 + base + lane], val);
            }
            __syncwarp();
            if (r < cn && lane < dt) sL[r * SL64 + base + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    // Reuse dead sK[0..17408) as FP32 scratch sT (at most 1024 floats = 4096 B)
    float* sT = reinterpret_cast<float*>(raw_sm);
    if (F & 32) {
        // Same fmaf chains in the same k order, but the chains a thread owns run interleaved and share their common operand load
        const int dc = tid & 15;
        {   // Step 2a: 4 chains, its 0,1 -> block 0, its 2,3 -> block 1
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = dc; k < 16; k++) {
                const float mA = sL[k * SL64 + dc], mB = sL[(32 + k) * SL64 + 32 + dc];
#pragma unroll
                for (int it = 0; it < 4; it++) {
                    const int idx = tid + 128 * it, blk = idx >> 8, dr = (idx & 255) >> 4;
                    acc[it] = fmaf(sL[(blk * 32 + 16 + dr) * SL64 + blk * 32 + k], blk ? mB : mA, acc[it]);
                }
            }
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int idx = tid + 128 * it, blk = idx >> 8, dr = (idx & 255) >> 4;
                sT[idx] = (blk * 32 + 16 + dr < cn) ? acc[it] : 0.f;
            }
        }
        __syncthreads();
        {   // Step 2b
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < 16; k++) {
                const float tA = sT[k * 16 + dc], tB = sT[256 + k * 16 + dc];
#pragma unroll
                for (int it = 0; it < 4; it++) {
                    const int idx = tid + 128 * it, blk = idx >> 8, dr = (idx & 255) >> 4;
                    if (k <= dr) acc[it] = fmaf(-sL[(blk * 32 + 16 + dr) * SL64 + blk * 32 + 16 + k], blk ? tB : tA, acc[it]);
                }
            }
#pragma unroll
            for (int it = 0; it < 4; it++) {
                const int idx = tid + 128 * it, blk = idx >> 8, dr = (idx & 255) >> 4;
                sL[(blk * 32 + 16 + dr) * SL64 + blk * 32 + dc] = (blk * 32 + 16 + dr < cn) ? acc[it] : 0.f;
            }
        }
        __syncthreads();
        const int dc3 = tid & 31, dr3 = tid >> 5;
        {   // Step 3a: 8 chains, rows 32 + dr3 + 4 * it, shared M column
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = dc3; k < 32; k++) {
                const float mv = sL[k * SL64 + dc3];
#pragma unroll
                for (int it = 0; it < 8; it++) acc[it] = fmaf(sL[(32 + dr3 + 4 * it) * SL64 + k], mv, acc[it]);
            }
#pragma unroll
            for (int it = 0; it < 8; it++) sT[tid + 128 * it] = (32 + dr3 + 4 * it < cn) ? acc[it] : 0.f;
        }
        __syncthreads();
        {   // Step 3b
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < 32; k++) {
                const float tv = sT[k * 32 + dc3];
#pragma unroll
                for (int it = 0; it < 8; it++) {
                    const int dr = dr3 + 4 * it;
                    if (k <= dr) acc[it] = fmaf(-sL[(32 + dr) * SL64 + 32 + k], tv, acc[it]);
                }
            }
#pragma unroll
            for (int it = 0; it < 8; it++) sL[(32 + dr3 + 4 * it) * SL64 + dc3] = (32 + dr3 + 4 * it < cn) ? acc[it] : 0.f;
        }
        __syncthreads();
    } else {
    // Step 2a: T_10 = L_10 @ M_00 and T_32 = L_32 @ M_22 (two 16x16 lower-tri products in parallel)
    for (int idx = tid; idx < 512; idx += 128) {
        const int blk = idx >> 8, rem = idx & 255, dr = rem >> 4, dc = rem & 15;
        const int r0b = blk * 32 + 16, c0b = blk * 32;
        float acc = 0.f;
        if (r0b + dr < cn) {
            for (int k = dc; k < 16; k++) acc = fmaf(sL[(r0b + dr) * SL64 + c0b + k], sL[(c0b + k) * SL64 + c0b + dc], acc);
        }
        sT[idx] = acc;
    }
    __syncthreads();
    // Step 2b: M_10 = -M_11 @ T_10 and M_32 = -M_33 @ T_32
    for (int idx = tid; idx < 512; idx += 128) {
        const int blk = idx >> 8, rem = idx & 255, dr = rem >> 4, dc = rem & 15;
        const int r0b = blk * 32 + 16, c0b = blk * 32;
        float acc = 0.f;
        if (r0b + dr < cn) {
            for (int k = 0; k <= dr; k++) acc = fmaf(-sL[(r0b + dr) * SL64 + r0b + k], sT[blk * 256 + k * 16 + dc], acc);
        }
        sL[(r0b + dr) * SL64 + c0b + dc] = acc;
    }
    __syncthreads();
    // Step 3a: T_bot = L_bot @ M_top (32x32)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int dr = idx >> 5, dc = idx & 31;
        float acc = 0.f;
        if (32 + dr < cn) {
            for (int k = dc; k < 32; k++) acc = fmaf(sL[(32 + dr) * SL64 + k], sL[k * SL64 + dc], acc);
        }
        sT[idx] = acc;
    }
    __syncthreads();
    // Step 3b: M_bot = -M_bot_diag @ T_bot (32x32)
    for (int idx = tid; idx < 1024; idx += 128) {
        const int dr = idx >> 5, dc = idx & 31;
        float acc = 0.f;
        if (32 + dr < cn) {
            for (int k = 0; k <= dr; k++) acc = fmaf(-sL[(32 + dr) * SL64 + 32 + k], sT[k * 32 + dc], acc);
        }
        sL[(32 + dr) * SL64 + dc] = acc;
    }
    __syncthreads();
    }
    if (F & 2) {
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, c = i & 15;
            const float4 v = *reinterpret_cast<const float4*>(sL + r * SL64 + c * 4);
            *reinterpret_cast<uint2*>(sM + r * S64 + c * 4) = make_uint2(pk2(v.x, v.y), pk2(v.z, v.w));
        }
    } else {
    for (int i = tid; i < 64 * 64; i += 128) {
        const int r = i >> 6, c = i & 63;
        sM[r * S64 + c] = __float2bfloat16_rn(sL[r * SL64 + c]);
    }
    }
    __syncthreads();
    // Phase 2: sKT[0..18432) and sVT[18432..36864) reuse sK+sL without touching sM[36864..46080)!
    bf16* sKT = reinterpret_cast<bf16*>(raw_sm);
    bf16* sVT = sKT + 128 * S64;
    if (CF) {
        // raw k/v columns of 32 rows + the 3 rows before them, conv per row with a sliding window (same values as act)
        const bf16* __restrict__ PV = CF == 1 ? act : Pv;
        const int ckc = 2048 + hk * 128 + tid, cvc = 4096 + hv * 128 + tid;
        float wk0 = 0.f, wk1 = 0.f, wk2 = 0.f, wk3 = 0.f;
        if (CF == 1) { wk0 = ld(cw + ckc * 4); wk1 = ld(cw + ckc * 4 + 1); wk2 = ld(cw + ckc * 4 + 2); wk3 = ld(cw + ckc * 4 + 3); }
        const float wv0 = ld(cw + cvc * 4), wv1 = ld(cw + cvc * 4 + 1), wv2 = ld(cw + cvc * 4 + 2), wv3 = ld(cw + cvc * 4 + 3);
        float kp[3], vp[3];
#pragma unroll
        for (int x = 0; x < 3; x++) {
            if (CF == 1) kp[x] = ld(cf_row(act, cst, r0 - 3 + x, sr0) + ckc); else kp[x] = 0.f;
            vp[x] = ld(cf_row(PV, cst, r0 - 3 + x, sr0) + cvc);
        }
#pragma unroll 1
        for (int tb = 0; tb < 16; tb += 8) {
            bf16 kraw[32], vraw[32];
#pragma unroll
            for (int x = 0; x < 32; x++) {
                const int t = tb * 4 + x;
                if (t < cn) {
                    kraw[x] = act[(size_t)(r0 + t) * SD + ckc];
                    vraw[x] = PV[(size_t)(r0 + t) * SD + cvc];
                } else { kraw[x] = __float2bfloat16_rn(0.f); vraw[x] = kraw[x]; }
            }
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int tq = tb + q;
                float kv[4], vv[4];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int t = tq * 4 + e;
                    const float kx = __bfloat162float(kraw[q * 4 + e]), vx = __bfloat162float(vraw[q * 4 + e]);
                    kv[e] = 0.f; vv[e] = 0.f;
                    if (t < cn) {
                        const float ka = CF == 1 ? cf_rb(conv_tap4(kp[0], kp[1], kp[2], kx, wk0, wk1, wk2, wk3)) : kx;
                        const float va = cf_rb(conv_tap4(vp[0], vp[1], vp[2], vx, wv0, wv1, wv2, wv3));
                        const float bt = sbeta[t];
                        const float bg = bt * sexp_g[t];
                        const float kf = ka * sexp_end[t];
                        kv[e] = bg * kf;
                        vv[e] = bt * va;
                    }
                    if (CF == 1) { kp[0] = kp[1]; kp[1] = kp[2]; kp[2] = kx; }
                    vp[0] = vp[1]; vp[1] = vp[2]; vp[2] = vx;
                }
                *reinterpret_cast<uint2*>(sKT + tid * S64 + tq * 4) = make_uint2(pk2(kv[0], kv[1]), pk2(kv[2], kv[3]));
                *reinterpret_cast<uint2*>(sVT + tid * S64 + tq * 4) = make_uint2(pk2(vv[0], vv[1]), pk2(vv[2], vv[3]));
            }
        }
    } else if ((F & 16) && (F & 256)) {
        // FERRITE_GDN_FAST & 256: raw k/v of 8 token quads loaded before any use (64 loads in flight), identical arithmetic
#pragma unroll 1
        for (int tb = 0; tb < 16; tb += 8) {
            bf16 kraw[32], vraw[32];
#pragma unroll
            for (int x = 0; x < 32; x++) {
                const int t = tb * 4 + x;
                if (t < cn) {
                    const bf16* a_ = act + (size_t)(r0 + t) * SD;
                    kraw[x] = a_[2048 + hk * 128 + tid];
                    vraw[x] = a_[4096 + hv * 128 + tid];
                } else { kraw[x] = __float2bfloat16_rn(0.f); vraw[x] = kraw[x]; }
            }
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int tq = tb + q;
                float kv[4], vv[4];
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int t = tq * 4 + e;
                    kv[e] = 0.f; vv[e] = 0.f;
                    if (t < cn) {
                        const float bt = sbeta[t];
                        const float bg = bt * sexp_g[t];
                        const float kf = __bfloat162float(kraw[q * 4 + e]) * sexp_end[t];
                        kv[e] = bg * kf;
                        vv[e] = bt * __bfloat162float(vraw[q * 4 + e]);
                    }
                }
                *reinterpret_cast<uint2*>(sKT + tid * S64 + tq * 4) = make_uint2(pk2(kv[0], kv[1]), pk2(kv[2], kv[3]));
                *reinterpret_cast<uint2*>(sVT + tid * S64 + tq * 4) = make_uint2(pk2(vv[0], vv[1]), pk2(vv[2], vv[3]));
            }
        }
    } else if (F & 16) {
        for (int tq = 0; tq < 16; tq++) {
            float kv[4], vv[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int t = tq * 4 + e;
                kv[e] = 0.f; vv[e] = 0.f;
                if (t < cn) {
                    const float bt = sbeta[t];
                    const float bg = bt * sexp_g[t];
                    const bf16* a_ = act + (size_t)(r0 + t) * SD;
                    const float kf = ld(a_ + 2048 + hk * 128 + tid) * sexp_end[t];
                    kv[e] = bg * kf;
                    vv[e] = bt * ld(a_ + 4096 + hv * 128 + tid);
                }
            }
            *reinterpret_cast<uint2*>(sKT + tid * S64 + tq * 4) = make_uint2(pk2(kv[0], kv[1]), pk2(kv[2], kv[3]));
            *reinterpret_cast<uint2*>(sVT + tid * S64 + tq * 4) = make_uint2(pk2(vv[0], vv[1]), pk2(vv[2], vv[3]));
        }
    } else if (F & 2) {
        for (int tq = 0; tq < 16; tq++) {
            float kv[4], vv[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int t = tq * 4 + e;
                kv[e] = 0.f; vv[e] = 0.f;
                if (t < cn) {
                    const float bt = sbeta[t];
                    const float bg = bt * sexp_g[t];
                    const int r = r0 + t;
                    kv[e] = bg * kbuf[(size_t)r * 2048 + hk * 128 + tid];
                    vv[e] = bt * ld(act + (size_t)r * SD + 4096 + hv * 128 + tid);
                }
            }
            *reinterpret_cast<uint2*>(sKT + tid * S64 + tq * 4) = make_uint2(pk2(kv[0], kv[1]), pk2(kv[2], kv[3]));
            *reinterpret_cast<uint2*>(sVT + tid * S64 + tq * 4) = make_uint2(pk2(vv[0], vv[1]), pk2(vv[2], vv[3]));
        }
    } else {
    for (int t = 0; t < 64; t++) {
        if (t < cn) {
            const float bt = sbeta[t];
            const float bg = bt * sexp_g[t];
            const int r = r0 + t;
            sKT[tid * S64 + t] = __float2bfloat16_rn(bg * kbuf[(size_t)r * 2048 + hk * 128 + tid]);
            sVT[tid * S64 + t] = __float2bfloat16_rn(bt * ld(act + (size_t)r * SD + 4096 + hv * 128 + tid));
        } else {
            sKT[tid * S64 + t] = __float2bfloat16_rn(0.f);
            sVT[tid * S64 + t] = __float2bfloat16_rn(0.f);
        }
    }
    }
    __syncthreads();

    // W = M @ K_scaled [64, 128] bf16 and U = M @ V_scaled [64, 128] f32 via zero-conflict 32-bit MMA loads!
    if (F & 4) {
        const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(sM + (m0 + g) * S64);
        const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(sM + (m0 + g + 8) * S64);
        for (int np = 0; np < 4; np++) {
            float cw[4][4], cu[4][4];
#pragma unroll
            for (int q = 0; q < 4; q++) { cw[q][0] = cw[q][1] = cw[q][2] = cw[q][3] = 0.f; cu[q][0] = cu[q][1] = cu[q][2] = cu[q][3] = 0.f; }
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const uint32_t a0 = mr0[ks * 8 + t4], a1 = mr1[ks * 8 + t4];
                const uint32_t a2 = mr0[ks * 8 + 4 + t4], a3 = mr1[ks * 8 + 4 + t4];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int d0 = (np * 4 + q) * 8;
                    const uint32_t* kc = reinterpret_cast<const uint32_t*>(sKT + (d0 + g) * S64);
                    const uint32_t* vc = reinterpret_cast<const uint32_t*>(sVT + (d0 + g) * S64);
                    mma_bf16(cw[q], a0, a1, a2, a3, kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
                    mma_bf16(cu[q], a0, a1, a2, a3, vc[ks * 8 + t4], vc[ks * 8 + 4 + t4]);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int d = (np * 4 + q) * 8 + 2 * t4;
                for (int h = 0; h < 2; h++) {
                    const int row = m0 + g + 8 * h;
                    *reinterpret_cast<uint32_t*>(wy_W + (ch_idx * 64 + row) * 128 + d) = pk2(cw[q][2 * h], cw[q][2 * h + 1]);
                    *reinterpret_cast<uint32_t*>(wy_U + (ch_idx * 64 + row) * 128 + d) = pk2(cu[q][2 * h], cu[q][2 * h + 1]);
                }
            }
        }
    } else {
    for (int nt = 0; nt < 16; nt++) {
        const int d0 = nt * 8;
        float cw[4] = {0.f, 0.f, 0.f, 0.f};
        float cu[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(sM + (m0 + g) * S64);
        const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(sM + (m0 + g + 8) * S64);
        const uint32_t* kc  = reinterpret_cast<const uint32_t*>(sKT + (d0 + g) * S64);
        const uint32_t* vc  = reinterpret_cast<const uint32_t*>(sVT + (d0 + g) * S64);
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const uint32_t a0 = mr0[ks * 8 + t4], a1 = mr1[ks * 8 + t4];
            const uint32_t a2 = mr0[ks * 8 + 4 + t4], a3 = mr1[ks * 8 + 4 + t4];
            mma_bf16(cw, a0, a1, a2, a3, kc[ks * 8 + t4], kc[ks * 8 + 4 + t4]);
            mma_bf16(cu, a0, a1, a2, a3, vc[ks * 8 + t4], vc[ks * 8 + 4 + t4]);
        }
        for (int h = 0; h < 2; h++) {
            const int row = m0 + g + 8 * h;
            for (int j = 0; j < 2; j++) {
                const int d = d0 + 2 * t4 + j;
                wy_W[(ch_idx * 64 + row) * 128 + d] = __float2bfloat16_rn(cw[2 * h + j]);
                wy_U[(ch_idx * 64 + row) * 128 + d] = __float2bfloat16_rn(cu[2 * h + j]);
            }
        }
    }
    }
}

// Kernel 2f: gdn_wy_recur_f (interleaved mma chains, packed stores, Kdec read pre-transposed)
// Kernel 2: gdn_wy_recur_b — grid (32, 2 * nseg) x 128, smem = 45056 B (44 KB -> 2 blocks/SM!)
// State S[128][64] lives 100% in registers Sr[2][8][4] in exact MMA layout; zero bank conflicts via transposed SbT/DbT/KdT!
template <typename ST>
static __device__ __forceinline__ void wy_recur_body(const int by,
        const bf16* __restrict__ wy_W, const bf16* __restrict__ wy_U, const bf16* __restrict__ wy_A,
        const bf16* __restrict__ wy_Kdec, const bf16* __restrict__ wy_Qs, const float* __restrict__ wy_gs,
        const int* __restrict__ chunks, const int* __restrict__ seg_ch,
        ST* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        float* __restrict__ carry = nullptr, int cbase = 0, int rnd = 0, int last = 1) {
    const int hv = blockIdx.x;
    const int half = by & 1, si = by >> 1;
    const int v0 = half * 64;
    const int cb = seg_ch[3 * si], ce = seg_ch[3 * si + 1], slot = seg_ch[3 * si + 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    constexpr int S128 = 136, S64 = 72;
    // Wave-invariant FP16 state rounding (single-segment prefill waves, FP16 state only; rnd = 0 or carry = null: old behaviour).
    // The FP16 state is rounded every rnd chunks counted from the pass start (cbase = this wave's first chunk) and at the end of
    // the pass, independent of the wave size: a wave that starts/ends between two rounding points carries the FP32 state
    // through `carry` (one slot, [hv][128][128] fp32) instead of the FP16 state buffer.
    const bool rmode = sizeof(ST) == 2 && carry != nullptr && rnd > 0 && !verify;
    const bool from_carry = rmode && cbase % rnd != 0;
    const bool to_carry = rmode && !last && (cbase + ce) % rnd != 0;
    float* Cg = rmode ? carry + (size_t)hv * 128 * 128 + v0 : nullptr;
    extern __shared__ uint8_t raw_sm[];
    // SbT[64][136] (17408B) + Xb[18432B] + DbT[64][72] (9216B) = 45056 B (44 KB!)
    bf16* SbT = reinterpret_cast<bf16*>(raw_sm);
    bf16* Xb  = SbT + 64 * S128;
    bf16* DbT = Xb + 128 * S64;

    // Load initial state slice S[0..127, v0..v0+63] DIRECTLY into registers Sr[2][8][4]!
    ST* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + v0;
    float Sr[2][8][4];
#pragma unroll
    for (int rt = 0; rt < 2; rt++) {
        const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            if (from_carry) {
                Sr[rt][nt][0] = Cg[(sr0 + g) * 128 + c0 + 2 * t4];
                Sr[rt][nt][1] = Cg[(sr0 + g) * 128 + c0 + 2 * t4 + 1];
                Sr[rt][nt][2] = Cg[(sr0 + g + 8) * 128 + c0 + 2 * t4];
                Sr[rt][nt][3] = Cg[(sr0 + g + 8) * 128 + c0 + 2 * t4 + 1];
            } else {
            Sr[rt][nt][0] = st_ld(Sg + (sr0 + g) * 128 + c0 + 2 * t4);
            Sr[rt][nt][1] = st_ld(Sg + (sr0 + g) * 128 + c0 + 2 * t4 + 1);
            Sr[rt][nt][2] = st_ld(Sg + (sr0 + g + 8) * 128 + c0 + 2 * t4);
            Sr[rt][nt][3] = st_ld(Sg + (sr0 + g + 8) * 128 + c0 + 2 * t4 + 1);
            }
        }
    }

    const int m0 = warp * 16;
    for (int ci = cb; ci < ce; ci++) {
        const int r0 = chunks[4 * ci], cn = chunks[4 * ci + 1];
        const size_t ch_idx = (size_t)ci * GDN_NV + hv;
        if (rmode && ci > cb && (cbase + ci) % rnd == 0) {
            // a rounding point inside this wave: same value as an FP16 store + reload at a wave boundary
#pragma unroll
            for (int rt = 0; rt < 2; rt++)
#pragma unroll
                for (int nt = 0; nt < 8; nt++)
#pragma unroll
                    for (int q = 0; q < 4; q++) Sr[rt][nt][q] = __half2float(__float2half_rn(Sr[rt][nt][q]));
        }
        // 1. Write transposed SbT[col][k] from registers Sr + load W[64][128] into Xb[64][S128]
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8 + 2 * t4;
                SbT[c0 * S128 + sr0 + g]           = __float2bfloat16_rn(Sr[rt][nt][0]);
                SbT[(c0 + 1) * S128 + sr0 + g]     = __float2bfloat16_rn(Sr[rt][nt][1]);
                SbT[c0 * S128 + sr0 + g + 8]       = __float2bfloat16_rn(Sr[rt][nt][2]);
                SbT[(c0 + 1) * S128 + sr0 + g + 8] = __float2bfloat16_rn(Sr[rt][nt][3]);
            }
        }
        const bf16* Wg = wy_W + ch_idx * 64 * 128;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            *reinterpret_cast<uint4*>(Xb + r * S128 + ch * 8) = *reinterpret_cast<const uint4*>(Wg + r * 128 + ch * 8);
        }
        __syncthreads();

        // 2. Delta = U - W @ S [64, 64] -> write dbuf (only if verify) & transposed DbT[col][row]
        const bf16* Ug = wy_U + ch_idx * 64 * 128 + v0;
        const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S128);
        const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S128);
        float acc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const uint32_t a0 = wr0[ks * 8 + t4], a1 = wr1[ks * 8 + t4], a2 = wr0[ks * 8 + 4 + t4], a3 = wr1[ks * 8 + 4 + t4];
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const uint32_t* sc = reinterpret_cast<const uint32_t*>(SbT + (nt * 8 + g) * S128);
                mma_bf16(acc[nt], a0, a1, a2, a3, sc[ks * 8 + t4], sc[ks * 8 + 4 + t4]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int c0 = nt * 8;
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                for (int j = 0; j < 2; j++) {
                    const int col = c0 + 2 * t4 + j;
                    const float dv = row < cn ? (ld(Ug + row * 128 + col) - acc[nt][2 * h + j]) : 0.f;
                    DbT[col * S64 + row] = __float2bfloat16_rn(dv);
                    if (dbuf && row < cn) dbuf[(size_t)(r0 + row) * GDN_VDIM + hv * 128 + v0 + col] = dv;
                }
            }
        }
        __syncthreads();

        // 3a. Load Qs into Xb -> Y[nt][4] = Qs @ S
        const bf16* Qsg = wy_Qs + ch_idx * 64 * 128;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            *reinterpret_cast<uint4*>(Xb + r * S128 + ch * 8) = *reinterpret_cast<const uint4*>(Qsg + r * 128 + ch * 8);
        }
        __syncthreads();
        float Y[8][4];
        const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S128);
        const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S128);
#pragma unroll
        for (int nt = 0; nt < 8; nt++) Y[nt][0] = Y[nt][1] = Y[nt][2] = Y[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const uint32_t a0 = qr0[ks * 8 + t4], a1 = qr1[ks * 8 + t4], a2 = qr0[ks * 8 + 4 + t4], a3 = qr1[ks * 8 + 4 + t4];
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const uint32_t* sc = reinterpret_cast<const uint32_t*>(SbT + (nt * 8 + g) * S128);
                mma_bf16(Y[nt], a0, a1, a2, a3, sc[ks * 8 + t4], sc[ks * 8 + 4 + t4]);
            }
        }
        __syncthreads();

        // 3b. Load A[64][64] into Xb (stride S64) -> Y += A @ Delta -> write ybuf
        const bf16* Ag = wy_A + ch_idx * 64 * 64;
        for (int i = tid; i < 64 * 8; i += 128) {
            const int r = i >> 3, ch = i & 7;
            *reinterpret_cast<uint4*>(Xb + r * S64 + ch * 8) = *reinterpret_cast<const uint4*>(Ag + r * 64 + ch * 8);
        }
        __syncthreads();
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g) * S64);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(Xb + (m0 + g + 8) * S64);
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const uint32_t a0 = ar0[ks * 8 + t4], a1 = ar1[ks * 8 + t4], a2 = ar0[ks * 8 + 4 + t4], a3 = ar1[ks * 8 + 4 + t4];
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const uint32_t* dc = reinterpret_cast<const uint32_t*>(DbT + (nt * 8 + g) * S64);
                mma_bf16(Y[nt], a0, a1, a2, a3, dc[ks * 8 + t4], dc[ks * 8 + 4 + t4]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            for (int h = 0; h < 2; h++) {
                const int row = m0 + g + 8 * h;
                if (row < cn)
                    *reinterpret_cast<uint32_t*>(ybuf + (size_t)(r0 + row) * GDN_VDIM + hv * 128 + v0 + nt * 8 + 2 * t4) = pk2(Y[nt][2 * h], Y[nt][2 * h + 1]);
            }
        }
        __syncthreads();

        // 4. Load Kdec transposed into Xb[128][S64] -> Sr = gs * Sr + Kdec^T @ Delta directly in registers!
        // Kdec stays row-major [t][d] in Xb (16-byte copies); the A operand (Kdec^T) is packed from two 16-bit loads per register
        const bf16* Kdg = wy_Kdec + ch_idx * 64 * 128;
        for (int i = tid; i < 64 * 16; i += 128) {
            const int r = i >> 4, ch = i & 15;
            *reinterpret_cast<uint4*>(Xb + r * S128 + ch * 8) = *reinterpret_cast<const uint4*>(Kdg + r * 128 + ch * 8);
        }
        __syncthreads();
        const float gs = wy_gs[ch_idx];
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
            const uint16_t* kx = reinterpret_cast<const uint16_t*>(Xb) + sr0 + g;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) { Sr[rt][nt][0] *= gs; Sr[rt][nt][1] *= gs; Sr[rt][nt][2] *= gs; Sr[rt][nt][3] *= gs; }
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                const int ta = ks * 16 + 2 * t4;
                const uint32_t a0 = (uint32_t)kx[ta * S128] | ((uint32_t)kx[(ta + 1) * S128] << 16);
                const uint32_t a1 = (uint32_t)kx[ta * S128 + 8] | ((uint32_t)kx[(ta + 1) * S128 + 8] << 16);
                const uint32_t a2 = (uint32_t)kx[(ta + 8) * S128] | ((uint32_t)kx[(ta + 9) * S128] << 16);
                const uint32_t a3 = (uint32_t)kx[(ta + 8) * S128 + 8] | ((uint32_t)kx[(ta + 9) * S128 + 8] << 16);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const uint32_t* dc = reinterpret_cast<const uint32_t*>(DbT + (nt * 8 + g) * S64);
                    mma_bf16(Sr[rt][nt], a0, a1, a2, a3, dc[ks * 8 + t4], dc[ks * 8 + 4 + t4]);
                }
            }
        }
        __syncthreads();
    }
    if (to_carry) {
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8;
                Cg[(sr0 + g) * 128 + c0 + 2 * t4]         = Sr[rt][nt][0];
                Cg[(sr0 + g) * 128 + c0 + 2 * t4 + 1]     = Sr[rt][nt][1];
                Cg[(sr0 + g + 8) * 128 + c0 + 2 * t4]     = Sr[rt][nt][2];
                Cg[(sr0 + g + 8) * 128 + c0 + 2 * t4 + 1] = Sr[rt][nt][3];
            }
        }
    } else if (!verify) {
#pragma unroll
        for (int rt = 0; rt < 2; rt++) {
            const int sr0 = (warp * 2 + rt) * 16;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int c0 = nt * 8;
                st_st(Sg + (sr0 + g) * 128 + c0 + 2 * t4,         Sr[rt][nt][0]);
                st_st(Sg + (sr0 + g) * 128 + c0 + 2 * t4 + 1,     Sr[rt][nt][1]);
                st_st(Sg + (sr0 + g + 8) * 128 + c0 + 2 * t4,     Sr[rt][nt][2]);
                st_st(Sg + (sr0 + g + 8) * 128 + c0 + 2 * t4 + 1, Sr[rt][nt][3]);
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_prep_f(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs) { PDL_ENTRY
    wy_prep_body(blockIdx.y, act, qbuf, kbuf, gbuf, bbuf, chunks, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_recur_f(
        const bf16* __restrict__ wy_W, const bf16* __restrict__ wy_U, const bf16* __restrict__ wy_A,
        const bf16* __restrict__ wy_Kdec, const bf16* __restrict__ wy_Qs, const float* __restrict__ wy_gs,
        const int* __restrict__ chunks, const int* __restrict__ seg_ch,
        float* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    wy_recur_body<float>(blockIdx.y, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs, chunks, seg_ch, state, dbuf, ybuf, verify);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_recur_f_h16(
        const bf16* __restrict__ wy_W, const bf16* __restrict__ wy_U, const bf16* __restrict__ wy_A,
        const bf16* __restrict__ wy_Kdec, const bf16* __restrict__ wy_Qs, const float* __restrict__ wy_gs,
        const int* __restrict__ chunks, const int* __restrict__ seg_ch,
        __half* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        float* __restrict__ carry, int cbase, int rnd, int last) { PDL_ENTRY
    wy_recur_body<__half>(blockIdx.y, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs, chunks, seg_ch, state, dbuf, ybuf, verify, carry, cbase, rnd, last);
}
// FERRITE_GDN_FAST & 128: one launch = recurrence of wave w (blockIdx.y < nry, buffer set R) + prep of wave w+1 (buffer set P).
// Prep never reads the state, so the two overlap instead of the 64 recurrence blocks running alone. grid (32, nry + chunks of w+1) x 128
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_f(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        float* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify, int nry) { PDL_ENTRY
    if ((int)blockIdx.y < nry) wy_recur_body<float>(blockIdx.y, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, dbuf, ybuf, verify);
    else wy_prep_body(blockIdx.y - nry, act, qbuf, kbuf, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_f_h16(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last) { PDL_ENTRY
    if ((int)blockIdx.y < nry) wy_recur_body<__half>(blockIdx.y, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, dbuf, ybuf, verify, carry, cbase, rnd, last);
    else wy_prep_body(blockIdx.y - nry, act, qbuf, kbuf, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs);
}

// pf-gdn FERRITE_GDN_CF & 1: prep / combo with the conv fused into the prep (act = P = gdn_proj output; cst = this slot's conv
// state, sr0 = first row of the (single) segment). The recurrence half is the unchanged gdn_wy_combo_f_h16 code.
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_prep_cf(
        const bf16* __restrict__ P, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0) { PDL_ENTRY
    wy_prep_body<1>(blockIdx.y, P, nullptr, nullptr, gbuf, bbuf, chunks, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs, cst, cw, sr0);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_cf_h16(
        const bf16* __restrict__ P, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, bf16* __restrict__ ybuf, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0) { PDL_ENTRY
    if ((int)blockIdx.y < nry) wy_recur_body<__half>(blockIdx.y, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, nullptr, ybuf, 0, carry, cbase, rnd, last);
    else wy_prep_body<1>(blockIdx.y - nry, P, nullptr, nullptr, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs, cst, cw, sr0);
}
// FERRITE_GDN_CF & 2: hcf_gpost_pack (kernels/hcf.cu, FERRITE_HCF bit 16) for one (row, head) per warp, the same code line by line
__device__ __forceinline__ uint32_t cfp_cvt_f32x4_e4m3x4(float f0, float f1, float f2, float f3) {
    unsigned short lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void cfp_bf2f(uint32_t packed, float& f0, float& f1) {
    f0 = __uint_as_float(packed << 16);
    f1 = __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t cfp_ue8m0_from_amax(float am, float& inv) {
    if (am <= 0.f) { inv = 0.f; return 127u; }
    uint32_t u = (__float_as_uint(am * (1.0f / 448.0f)) + 0x007fffffu) >> 23;
    if (u < 1u) u = 1u;
    if (u > 254u) u = 254u;
    inv = __uint_as_float((254u - u) << 23);
    return u;
}
__device__ __forceinline__ float cfp_bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void cfp_post_item(const bf16* __restrict__ ybuf, const bf16* __restrict__ z, const bf16* __restrict__ normw,
        uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, const int r, const int hv, const int lane) {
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
        cfp_bfr(cfp_bfr(y0.x * rinv) * nw0.x) / (1.0f + __expf(-z0.x)),
        cfp_bfr(cfp_bfr(y0.y * rinv) * nw0.y) / (1.0f + __expf(-z0.y)));
    const __nv_bfloat162 o23 = __floats2bfloat162_rn(
        cfp_bfr(cfp_bfr(y1.x * rinv) * nw1.x) / (1.0f + __expf(-z1.x)),
        cfp_bfr(cfp_bfr(y1.y * rinv) * nw1.y) / (1.0f + __expf(-z1.y)));
    uint2 ov; ov.x = *reinterpret_cast<const uint32_t*>(&o01); ov.y = *reinterpret_cast<const uint32_t*>(&o23);
    float v[4];
    cfp_bf2f(ov.x, v[0], v[1]); cfp_bf2f(ov.y, v[2], v[3]);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    float inv;
    const uint32_t sc = cfp_ue8m0_from_amax(am, inv);
    *reinterpret_cast<uint32_t*>(xq + off) = cfp_cvt_f32x4_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    if ((lane & 7) == 0) xs[off >> 5] = (uint8_t)sc;
}
// combo_cf + the post of the rows [pr0, pr0 + prn) (the previous wave): blocks y >= nry + ncp, one (row, head) item per warp
// in a grid-stride loop over the post blocks. grid (32, nry + ncp + npy) x 128
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_cfp_h16(
        const bf16* __restrict__ P, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, bf16* __restrict__ ybuf, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0,
        int ncp, const bf16* __restrict__ z, const bf16* __restrict__ normw, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, int pr0, int prn) { PDL_ENTRY
    const int by = blockIdx.y;
    if (by < nry) wy_recur_body<__half>(by, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, nullptr, ybuf, 0, carry, cbase, rnd, last);
    else if (by < nry + ncp) wy_prep_body<1>(by - nry, P, nullptr, nullptr, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs, cst, cw, sr0);
    else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nw = (gridDim.y - nry - ncp) * gridDim.x * 4;
        for (int it = ((by - nry - ncp) * gridDim.x + blockIdx.x) * 4 + warp; it < prn * 32; it += nw)
            cfp_post_item(ybuf, z, normw, xq, xs, pr0 + (it >> 5), it & 31, lane);
    }
}
// FERRITE_GDN_CF & 4: gdn_conv_par_f's d >= 3 rows as one (row, 512-channel block) item per block-iteration (rows
// [cr0, cr0 + crn) must lie 3+ rows inside the segment, so neither the conv state nor curb is touched)
__device__ __forceinline__ void cfc_conv_item(const bf16* __restrict__ P, const bf16* __restrict__ cw, bf16* __restrict__ act, const int r, const int c) {
    const uint4 wa = *reinterpret_cast<const uint4*>(cw + c * 4), wb = *reinterpret_cast<const uint4*>(cw + c * 4 + 8);
    float w[16];
    unpk4(make_uint2(wa.x, wa.y), w); unpk4(make_uint2(wa.z, wa.w), w + 4); unpk4(make_uint2(wb.x, wb.y), w + 8); unpk4(make_uint2(wb.z, wb.w), w + 12);
    const uint2 b3 = *reinterpret_cast<const uint2*>(P + (size_t)r * SD + c);
    const uint2 b2 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 1) * SD + c);
    const uint2 b1 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 2) * SD + c);
    const uint2 b0 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 3) * SD + c);
    float x0[4], x1[4], x2[4], x3[4], o[4];
    unpk4(b0, x0); unpk4(b1, x1); unpk4(b2, x2); unpk4(b3, x3);
#pragma unroll
    for (int e = 0; e < 4; e++) o[e] = conv_tap4(x0[e], x1[e], x2[e], x3[e], w[4 * e], w[4 * e + 1], w[4 * e + 2], w[4 * e + 3]);
    *reinterpret_cast<uint2*>(act + (size_t)r * SD + c) = make_uint2(pk2(o[0], o[1]), pk2(o[2], o[3]));
}
// recurrence of wave w + prep of wave w+1 (from act, as gdn_wy_combo_f_h16) + conv of the rows [cr0, cr0 + crn) (wave w+2) +
// optional post (FERRITE_GDN_CF & 2) of rows [pr0, pr0 + prn). grid (32, nry + ncp + ncy + npy) x 128
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_cx_h16(
        const bf16* __restrict__ act, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, bf16* __restrict__ ybuf, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last,
        int ncp, const bf16* __restrict__ P, const bf16* __restrict__ cw, bf16* __restrict__ actw, int ncy, int cr0, int crn,
        const bf16* __restrict__ z, const bf16* __restrict__ normw, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, int pr0, int prn) { PDL_ENTRY
    const int by = blockIdx.y;
    if (by < nry) wy_recur_body<__half>(by, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, nullptr, ybuf, 0, carry, cbase, rnd, last);
    else if (by < nry + ncp) wy_prep_body(by - nry, act, nullptr, nullptr, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs);
    else if (by < nry + ncp + ncy) {
        // item = (row, 512-channel block): 16 per row, thread = 4 channels
        const int nb = ncy * gridDim.x;
        for (int it = (by - nry - ncp) * gridDim.x + blockIdx.x; it < crn * 16; it += nb)
            cfc_conv_item(P, cw, actw, cr0 + (it >> 4), (it & 15) * 512 + threadIdx.x * 4);
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nw = (gridDim.y - nry - ncp - ncy) * gridDim.x * 4;
        for (int it = ((by - nry - ncp - ncy) * gridDim.x + blockIdx.x) * 4 + warp; it < prn * 32; it += nw)
            cfp_post_item(ybuf, z, normw, xq, xs, pr0 + (it >> 5), it & 31, lane);
    }
}
// FERRITE_GDN_CF & 8: q/k conv by gdn_conv_par_f (channels < 4096 only), v conv inside the prep (one evaluation per element)
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_prep_cv(
        const bf16* __restrict__ act, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0, const bf16* __restrict__ P) { PDL_ENTRY
    wy_prep_body<2>(blockIdx.y, act, nullptr, nullptr, gbuf, bbuf, chunks, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs, cst, cw, sr0, P);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_cv_h16(
        const bf16* __restrict__ act, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, bf16* __restrict__ ybuf, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0, const bf16* __restrict__ P) { PDL_ENTRY
    if ((int)blockIdx.y < nry) wy_recur_body<__half>(blockIdx.y, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, nullptr, ybuf, 0, carry, cbase, rnd, last);
    else wy_prep_body<2>(blockIdx.y - nry, act, nullptr, nullptr, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs, cst, cw, sr0, P);
}
// FERRITE_GDN_CF & 16: k conv by gdn_conv_par_f (channels 2048..4095 only), q and v convolved inside the prep
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_prep_cq(
        const bf16* __restrict__ act, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunks,
        bf16* __restrict__ wy_W, bf16* __restrict__ wy_U, bf16* __restrict__ wy_A,
        bf16* __restrict__ wy_Kdec, bf16* __restrict__ wy_Qs, float* __restrict__ wy_gs,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0, const bf16* __restrict__ P) { PDL_ENTRY
    wy_prep_body<3>(blockIdx.y, act, nullptr, nullptr, gbuf, bbuf, chunks, wy_W, wy_U, wy_A, wy_Kdec, wy_Qs, wy_gs, cst, cw, sr0, P);
}
extern "C" __global__ void __launch_bounds__(128, 2) gdn_wy_combo_cq_h16(
        const bf16* __restrict__ act, const float* __restrict__ gbuf, const float* __restrict__ bbuf, const int* __restrict__ chunksP,
        bf16* __restrict__ pW, bf16* __restrict__ pU, bf16* __restrict__ pA, bf16* __restrict__ pKdec, bf16* __restrict__ pQs, float* __restrict__ pgs,
        const bf16* __restrict__ rW, const bf16* __restrict__ rU, const bf16* __restrict__ rA,
        const bf16* __restrict__ rKdec, const bf16* __restrict__ rQs, const float* __restrict__ rgs,
        const int* __restrict__ chunksR, const int* __restrict__ seg_ch,
        __half* __restrict__ state, bf16* __restrict__ ybuf, int nry,
        float* __restrict__ carry, int cbase, int rnd, int last,
        const bf16* __restrict__ cst, const bf16* __restrict__ cw, int sr0, const bf16* __restrict__ P) { PDL_ENTRY
    if ((int)blockIdx.y < nry) wy_recur_body<__half>(blockIdx.y, rW, rU, rA, rKdec, rQs, rgs, chunksR, seg_ch, state, nullptr, ybuf, 0, carry, cbase, rnd, last);
    else wy_prep_body<3>(blockIdx.y - nry, act, nullptr, nullptr, gbuf, bbuf, chunksP, pW, pU, pA, pKdec, pQs, pgs, cst, cw, sr0, P);
}
// FERRITE_GDN_CF: conv state update of the single prefill segment [sr0, sr1) (gdn_conv_par_f's d == 0 tail). Run after every
// prep that reads the old state. grid (SD / 1024) x 256
extern "C" __global__ void __launch_bounds__(256) gdn_conv_state_cf(const bf16* __restrict__ P, bf16* __restrict__ cst, int sr0, int sr1) { PDL_ENTRY
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= SD) return;
    const int n = sr1 - sr0;
    uint2 v[3];
#pragma unroll
    for (int jn = 0; jn < 3; jn++) {
        const int q = n + jn;
        v[jn] = q < 3 ? *reinterpret_cast<const uint2*>(cst + (size_t)q * SD + c) : *reinterpret_cast<const uint2*>(P + (size_t)(sr0 + q - 3) * SD + c);
    }
#pragma unroll
    for (int jn = 0; jn < 3; jn++) *reinterpret_cast<uint2*>(cst + (size_t)jn * SD + c) = v[jn];
}

// gdn_pre_b without the q/k FP32 buffers (FERRITE_GDN_FAST & 16: the WY prep normalises q/k itself): grid (ceil(M/4)) x 128
extern "C" __global__ void __launch_bounds__(128) gdn_pre_gb_f(const float* __restrict__ ba, const bf16* __restrict__ A_log,
        const bf16* __restrict__ dt_bias, float* __restrict__ gbuf, float* __restrict__ bbuf, int M) { PDL_ENTRY
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), hv = threadIdx.x & 31;
    if (r >= M) return;
    const float dtb = ld(dt_bias + hv), al = expf(ld(A_log + hv));
    const float b = bfr(ba[r * GDN_BA + hv]), a = bfr(ba[r * GDN_BA + GDN_NV + hv]);
    const float xa = a + dtb;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    gbuf[r * GDN_NV + hv] = expf(-al * sp);
    bbuf[r * GDN_NV + hv] = bfr(sigm(b));
}

// FERRITE_GDN_FAST & 64: gdn_conv_par_b with 4 channels per thread (8-byte loads/stores), same per-element arithmetic. grid (SD/1024, M) x 256
extern "C" __global__ void __launch_bounds__(256) gdn_conv_par_f(const bf16* __restrict__ P, bf16* __restrict__ cstate, const bf16* __restrict__ cw,
        bf16* __restrict__ act, const int* __restrict__ seg, int nseg, bf16* __restrict__ curb, int verify) { PDL_ENTRY
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int r = blockIdx.y;
    if (c >= SD) return;
    int r0 = 0, r1 = 0, slot = 0;
    for (int s = 0; s < nseg; s++) {
        const int a = seg[3 * s], b = seg[3 * s + 1];
        if (r >= a && r < b) { r0 = a; r1 = b; slot = seg[3 * s + 2]; break; }
    }
    bf16* st = cstate + (size_t)slot * 3 * SD;
    const int d = r - r0, n = r1 - r0;
    // Race-free state handling: the d == 0 thread does every read of the conv state (rows 0..2 of the segment) and then the
    // state update, so no other block reads st while it is written. Rows 1 and 2 are produced by that thread.
    if (d == 1 || d == 2) return;
    const uint4 wa = *reinterpret_cast<const uint4*>(cw + c * 4), wb = *reinterpret_cast<const uint4*>(cw + c * 4 + 8);
    float w[16];
    unpk4(make_uint2(wa.x, wa.y), w); unpk4(make_uint2(wa.z, wa.w), w + 4); unpk4(make_uint2(wb.x, wb.y), w + 8); unpk4(make_uint2(wb.z, wb.w), w + 12);
    if (d >= 3) {
        const uint2 b3 = *reinterpret_cast<const uint2*>(P + (size_t)r * SD + c);
        const uint2 b2 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 1) * SD + c);
        const uint2 b1 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 2) * SD + c);
        const uint2 b0 = *reinterpret_cast<const uint2*>(P + (size_t)(r - 3) * SD + c);
        float x0[4], x1[4], x2[4], x3[4], o[4];
        unpk4(b0, x0); unpk4(b1, x1); unpk4(b2, x2); unpk4(b3, x3);
#pragma unroll
        for (int e = 0; e < 4; e++) o[e] = conv_tap4(x0[e], x1[e], x2[e], x3[e], w[4 * e], w[4 * e + 1], w[4 * e + 2], w[4 * e + 3]);
        *reinterpret_cast<uint2*>(act + (size_t)r * SD + c) = make_uint2(pk2(o[0], o[1]), pk2(o[2], o[3]));
        if (curb) *reinterpret_cast<uint2*>(curb + (size_t)r * SD + c) = b3;
        return;
    }
    // d == 0: X = [st0, st1, st2, P[r0], P[r0 + 1], ...]; row dd uses X[dd .. dd + 3]; the new state is X[n .. n + 2]
    uint2 X[6];
    X[0] = *reinterpret_cast<const uint2*>(st + c);
    X[1] = *reinterpret_cast<const uint2*>(st + SD + c);
    X[2] = *reinterpret_cast<const uint2*>(st + 2 * SD + c);
#pragma unroll
    for (int i = 0; i < 3; i++) X[3 + i] = i < n ? *reinterpret_cast<const uint2*>(P + (size_t)(r0 + i) * SD + c) : make_uint2(0u, 0u);
#pragma unroll
    for (int dd = 0; dd < 3; dd++) {
        if (dd >= n) break;
        float x0[4], x1[4], x2[4], x3[4], o[4];
        unpk4(X[dd], x0); unpk4(X[dd + 1], x1); unpk4(X[dd + 2], x2); unpk4(X[dd + 3], x3);
#pragma unroll
        for (int e = 0; e < 4; e++) o[e] = conv_tap4(x0[e], x1[e], x2[e], x3[e], w[4 * e], w[4 * e + 1], w[4 * e + 2], w[4 * e + 3]);
        *reinterpret_cast<uint2*>(act + (size_t)(r0 + dd) * SD + c) = make_uint2(pk2(o[0], o[1]), pk2(o[2], o[3]));
        if (curb) *reinterpret_cast<uint2*>(curb + (size_t)(r0 + dd) * SD + c) = X[dd + 3];
    }
    if (!verify) {
#pragma unroll
        for (int jn = 0; jn < 3; jn++) {
            const int q = n + jn;   // X index of the new state row jn (bf16 -> float -> bf16 is the identity)
            const uint2 v = q < 3 ? X[q] : *reinterpret_cast<const uint2*>(P + (size_t)(r0 + q - 3) * SD + c);
            *reinterpret_cast<uint2*>(st + jn * SD + c) = v;
        }
    }
}

// ---------------- measurement only (FERRITE_ATTN_ABL): attn_tc_direct_b with parts switched off ----------------
// abl bits: 1 no K tile copy, 2 no V tile copy, 4 no QK mma, 8 no PV mma
extern "C" __global__ void __launch_bounds__(128, 3) attn_tc_direct_abl(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel,
        const int* __restrict__ ncomp, bf16* __restrict__ gated, int abl) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[ATK * 256];
    __shared__ __align__(16) bf16 sV[ATK * 256];
    __shared__ __align__(16) bf16 sP[8][ATK];
    __shared__ float sMax[8][4];
    __shared__ float sSum[8][4];
    const int kh = blockIdx.x, r = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    const int* sl = sel + (size_t)r * 512;
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    uint32_t qa[16][2];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4];
            qa[ks][1] = q0[ks * 8 + 4 + t4];
        }
    }
    float o[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = 0.f; o[i][1] = 0.f; }
    auto load_tile = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, n - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            if (abl & 16) continue;
            const bool v = kk < cn;
            const int tt = c0 + kk;
            const int key = (abl & 64) ? (v ? tt : 0) : v ? (comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v && !(abl & (smem == sK ? 1 : 2)));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float m_run = -INFINITY, l_run = 0.f;
    if (n > 0) load_tile(sK, kc, 0);
    for (int c0 = 0; c0 < n; c0 += ATK) {
        const int cn = min(ATK, n - c0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap V load for c0 with QK MMA + softmax
        load_tile(sV, vc, c0);
        // QK MMA via ldmatrix.x2 (zero bank conflicts)
        float c0_ = 0.f, c1_ = 0.f;
        {
            const int krow = warp * 8 + (lane & 7);
            const int kswz = krow & 7;
            const int khalf = (lane >> 3) & 1;
            float z2 = 0.f, z3 = 0.f;
#pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                const int pc = ks * 2 + khalf;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ kswz)) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                if (abl & 4) continue;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c0_), "+f"(c1_), "+f"(z2), "+f"(z3)
                             : "r"(qa[ks][0]), "r"(0u), "r"(qa[ks][1]), "r"(0u), "r"(kb0), "r"(kb1));
            }
        }
        // In-register warp-shuffle softmax (rows 0..7 only)
        const int col = warp * 8 + 2 * t4;
        const float sv0 = col < cn ? c0_ * 0.0625f : -INFINITY;
        const float sv1 = col + 1 < cn ? c1_ * 0.0625f : -INFINITY;
        float mc = fmaxf(sv0, sv1);
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        if (t4 == 0) sMax[g][warp] = mc;
        __syncthreads();
        mc = fmaxf(fmaxf(sMax[g][0], sMax[g][1]), fmaxf(sMax[g][2], sMax[g][3]));
        const float mn = fmaxf(m_run, mc), alpha = (abl & 32) ? 1.0f : expf(m_run - mn);
        const float p0 = (abl & 32) ? sv0 - mn : expf(sv0 - mn), p1 = (abl & 32) ? sv1 - mn : expf(sv1 - mn);
        sP[g][col]     = __float2bfloat16_rn(p0);
        sP[g][col + 1] = __float2bfloat16_rn(p1);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (t4 == 0) sSum[g][warp] = ps;
        // Wait for sV arrival AND synchronize sP + sSum (also guarantees all warps finished reading sK)
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap next sK load with PV MMA
        if (c0 + ATK < n) load_tile(sK, kc, c0 + ATK);
        l_run = l_run * alpha + (sSum[g][0] + sSum[g][1] + sSum[g][2] + sSum[g][3]);
        m_run = mn;
#pragma unroll
        for (int i = 0; i < 8; i++) { o[i][0] *= alpha; o[i][1] *= alpha; }
#pragma unroll
        for (int ks = 0; ks < ATK / 16; ks++) {
            const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4];
            const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4];
            const int vrow = ks * 16 + (lane & 15);
            const int vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int pc = warp * 8 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                float z2 = 0.f, z3 = 0.f;
                if (abl & 8) continue;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(z2), "+f"(z3)
                             : "r"(pa0), "r"(0u), "r"(pa2), "r"(0u), "r"(b0), "r"(b1));
            }
        }
    }
    const float inv_l = 1.0f / l_run;
    const int h = kh * ATTN_QPKV + g;
    const bf16* qgr = qg + (size_t)r * ATTN_QG + (size_t)h * 512 + 256;
    bf16* gtr = gated + (size_t)r * ATTN_QOUT + (size_t)h * 256;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        const float o0 = bfr(o[nt][0] * inv_l), o1 = bfr(o[nt][1] * inv_l);
        const float g0 = ld(qgr + d), g1 = ld(qgr + d + 1);
        gtr[d]     = __float2bfloat16_rn(o0 / (1.0f + expf(-g0)));
        gtr[d + 1] = __float2bfloat16_rn(o1 / (1.0f + expf(-g1)));
    }
}

// ---------------- FERRITE_ATTNX bit 1: attn_tc_direct_b with the QSA selection staged in shared memory ----------------
// Identical tiles, copies, mma chains and softmax. The only change: the 8 selected block indices of a tile are brought
// into a 4-slot shared-memory ring with cp.async two tiles ahead, so building the copy addresses of a tile costs
// shared-memory reads instead of blocking global loads (a warp stalls on every global load it issues).
extern "C" __global__ void __launch_bounds__(128, 3) attn_tc_direct_x2(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos, const int* __restrict__ sel,
        const int* __restrict__ ncomp, bf16* __restrict__ gated) { PDL_ENTRY
    // dynamic shared memory, ATTN_X2_SMEM bytes: three CTAs must fit the 100 KiB of an SM (static arrays got padded past a third)
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);
    bf16* sV = sK + ATK * 256;
    bf16 (*sP)[ATK] = reinterpret_cast<bf16 (*)[ATK]>(sV + ATK * 256);
    float (*sMax)[4] = reinterpret_cast<float (*)[4]>(dsm + 2 * ATK * 512 + 8 * ATK * 2);
    float (*sSum)[4] = sMax + 8;
    int (*sSel)[8] = reinterpret_cast<int (*)[8]>(sSum + 8);      // ring: slot (tile & 3) holds the 8 selected blocks of that tile
    const int kh = blockIdx.x, r = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int end = rpos[r] + 1;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + end - 4 * comp : end;
    const int* sl = sel + (size_t)r * 512;
    const bf16* kc = kcache + (size_t)rslot[r] * maxpos * 512;
    const bf16* vc = vcache + (size_t)rslot[r] * maxpos * 512;
    uint32_t qa[16][2];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4];
            qa[ks][1] = q0[ks * 8 + 4 + t4];
        }
    }
    float o[8][2];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = 0.f; o[i][1] = 0.f; }
    // selected blocks of tile c0 (8 ints) requested into the ring; joins the cp.async group being built
    auto sel_req = [&](int c0) {
        if (comp > 0 && c0 < 2048 && c0 < n && tid < 2) cp16_a(&sSel[(c0 >> 5) & 3][tid * 4], sl + (c0 >> 2) + tid * 4, true);
    };
    auto load_tile = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, n - c0);
        const int* ss = sSel[(c0 >> 5) & 3];
        const bool selt = comp > 0 && c0 < 2048;        // c0 is a multiple of 32: a tile never straddles position 2048
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const int tt = c0 + kk;
            const int key = v ? (comp > 0 ? (selt ? 4 * ss[kk >> 2] + (kk & 3) : 4 * comp + tt - 2048) : tt) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float m_run = -INFINITY, l_run = 0.f;
    if (n > 0) {
        sel_req(0); sel_req(ATK);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tile(sK, kc, 0);
    }
    for (int c0 = 0; c0 < n; c0 += ATK) {
        const int cn = min(ATK, n - c0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap V load for c0 with QK MMA + softmax; the selection of tile c0 + 64 rides in the same group
        // (slot (c0/32 + 2) & 3 was last read for tile c0 - 64, whose loads were issued before this barrier)
        sel_req(c0 + 2 * ATK);
        load_tile(sV, vc, c0);
        // QK MMA via ldmatrix.x2 (zero bank conflicts)
        float c0_ = 0.f, c1_ = 0.f;
        {
            const int krow = warp * 8 + (lane & 7);
            const int kswz = krow & 7;
            const int khalf = (lane >> 3) & 1;
            float z2 = 0.f, z3 = 0.f;
#pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                const int pc = ks * 2 + khalf;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ kswz)) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c0_), "+f"(c1_), "+f"(z2), "+f"(z3)
                             : "r"(qa[ks][0]), "r"(0u), "r"(qa[ks][1]), "r"(0u), "r"(kb0), "r"(kb1));
            }
        }
        // In-register warp-shuffle softmax (rows 0..7 only)
        const int col = warp * 8 + 2 * t4;
        const float sv0 = col < cn ? c0_ * 0.0625f : -INFINITY;
        const float sv1 = col + 1 < cn ? c1_ * 0.0625f : -INFINITY;
        float mc = fmaxf(sv0, sv1);
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        if (t4 == 0) sMax[g][warp] = mc;
        __syncthreads();
        mc = fmaxf(fmaxf(sMax[g][0], sMax[g][1]), fmaxf(sMax[g][2], sMax[g][3]));
        const float mn = fmaxf(m_run, mc), alpha = expf(m_run - mn);
        const float p0 = expf(sv0 - mn), p1 = expf(sv1 - mn);
        sP[g][col]     = __float2bfloat16_rn(p0);
        sP[g][col + 1] = __float2bfloat16_rn(p1);
        float ps = p0 + p1;
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (t4 == 0) sSum[g][warp] = ps;
        // Wait for sV arrival AND synchronize sP + sSum (also guarantees all warps finished reading sK)
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Overlap next sK load with PV MMA
        if (c0 + ATK < n) load_tile(sK, kc, c0 + ATK);
        l_run = l_run * alpha + (sSum[g][0] + sSum[g][1] + sSum[g][2] + sSum[g][3]);
        m_run = mn;
#pragma unroll
        for (int i = 0; i < 8; i++) { o[i][0] *= alpha; o[i][1] *= alpha; }
#pragma unroll
        for (int ks = 0; ks < ATK / 16; ks++) {
            const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4];
            const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4];
            const int vrow = ks * 16 + (lane & 15);
            const int vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                const int pc = warp * 8 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                float z2 = 0.f, z3 = 0.f;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(z2), "+f"(z3)
                             : "r"(pa0), "r"(0u), "r"(pa2), "r"(0u), "r"(b0), "r"(b1));
            }
        }
    }
    const float inv_l = 1.0f / l_run;
    const int h = kh * ATTN_QPKV + g;
    const bf16* qgr = qg + (size_t)r * ATTN_QG + (size_t)h * 512 + 256;
    bf16* gtr = gated + (size_t)r * ATTN_QOUT + (size_t)h * 256;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        const float o0 = bfr(o[nt][0] * inv_l), o1 = bfr(o[nt][1] * inv_l);
        const float g0 = ld(qgr + d), g1 = ld(qgr + d + 1);
        gtr[d]     = __float2bfloat16_rn(o0 / (1.0f + expf(-g0)));
        gtr[d + 1] = __float2bfloat16_rn(o1 / (1.0f + expf(-g1)));
    }
}

// ---------------- FERRITE_MEMX bit 1 (2026-12-12): write-back without the normed stream ----------------
// hc_wb_norm_b with the 64 MiB normed store removed: the row's four 1/rms factors go to rinv_out [M][4] instead and the
// HC down / up kernels rebuild normed = bf16(h * rinv * (1 + nw)) from h on the fly (gx_dense_xqh, tc_mxf8_upmix_x2).
// Same arithmetic, same reduction trees; the next inject is still computed here from the in-register normed values.
extern "C" __global__ void __launch_bounds__(1024) hc_wb_rinv_b(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ slots, const float* __restrict__ wts, int nslots, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, float* __restrict__ rinv_out,
        const bf16* __restrict__ inj_w, float* __restrict__ inj_out) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t ro = (size_t)r * SD;
    float b[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int d = tid + k * 1024;
        if (branch_bf) {
            b[k] = ld(branch_bf + (size_t)r * D + d);
        } else if (nslots < 0) {
            b[k] = bfr(slots[(size_t)r * D + d] + ld(sd_bf + (size_t)r * D + d) * wts[r * MOE_NSLOTS + MOE_TOPK]);
        } else {
            float a = 0.f;
            for (int j = 0; j < nslots; j++) {
                float v;
                if (sb && j < MOE_TOPK) v = ld(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else if (sd_bf && j == MOE_TOPK) v = ld(sd_bf + (size_t)r * D + d);
                else v = bfr(slots[((size_t)r * MOE_NSLOTS + j) * D + d]);
                a += v * wts[r * MOE_NSLOTS + j];
            }
            b[k] = bfr(a);
        }
    }
    const float inj0 = inj[r * 4 + 0], inj1 = inj[r * 4 + 1], inj2 = inj[r * 4 + 2], inj3 = inj[r * 4 + 3];
    const float injs[4] = {inj0, inj1, inj2, inj3};
    float ia0 = 0.f, ia1 = 0.f, ia2 = 0.f, ia3 = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) {
        const size_t so = (size_t)s * D;
        const float h0 = bfr(ld(h + ro + so + tid) + bfr(b[0] * injs[s]));
        const float h1 = bfr(ld(h + ro + so + tid + 1024) + bfr(b[1] * injs[s]));
        h[ro + so + tid] = __float2bfloat16_rn(h0);
        h[ro + so + tid + 1024] = __float2bfloat16_rn(h1);
        const float ss = block_sum(h0 * h0 + h1 * h1);
        const float rinv = 1.0f / sqrtf(ss / D + 1e-6f);
        if (tid == 0) rinv_out[r * 4 + s] = rinv;
        if (inj_w) {
            const bf16 n0 = __float2bfloat16_rn(h0 * rinv * (1.0f + ld(nw + so + tid)));
            const bf16 n1 = __float2bfloat16_rn(h1 * rinv * (1.0f + ld(nw + so + tid + 1024)));
            const float nf0 = __bfloat162float(n0), nf1 = __bfloat162float(n1);
            const size_t o0 = so + tid, o1 = so + tid + 1024;
            ia0 = fmaf(nf0, ld(inj_w + (size_t)0 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)0 * SD + o1), ia0));
            ia1 = fmaf(nf0, ld(inj_w + (size_t)1 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)1 * SD + o1), ia1));
            ia2 = fmaf(nf0, ld(inj_w + (size_t)2 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)2 * SD + o1), ia2));
            ia3 = fmaf(nf0, ld(inj_w + (size_t)3 * SD + o0), fmaf(nf1, ld(inj_w + (size_t)3 * SD + o1), ia3));
        }
    }
    if (inj_w) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ia0 += __shfl_xor_sync(0xffffffffu, ia0, o);
            ia1 += __shfl_xor_sync(0xffffffffu, ia1, o);
            ia2 += __shfl_xor_sync(0xffffffffu, ia2, o);
            ia3 += __shfl_xor_sync(0xffffffffu, ia3, o);
        }
        __shared__ float ism[4][32];
        const int w = tid >> 5, l = tid & 31;
        if (l == 0) { ism[0][w] = ia0; ism[1][w] = ia1; ism[2][w] = ia2; ism[3][w] = ia3; }
        __syncthreads();
        if (tid < 4) {
            float sv = 0.f;
#pragma unroll
            for (int j = 0; j < 32; j++) sv += ism[tid][j];
            const float v = bfr(bfr(sv) / 4.0f);
            inj_out[r * 4 + tid] = bfr(2.0f * bfr(sigm(v)));
        }
    }
}

// ---------------- Zero-spill 4-warp coalesced register-split GDN scan (2026-12-12) ----------------
// Splits K=128 across 4 warps (32 K-rows/warp -> St[32] in registers, 0 spills!) while lane=0..31 spans
// 32 contiguous V-cols (128-byte perfectly coalesced global loads/stores). grid (32, 4 * nseg) x 128.
template <typename ST>
static __device__ __forceinline__ void gdn_scan_k4_impl(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, ST* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) {
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int qtr = blockIdx.y & 3, si = blockIdx.y >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = qtr * 32 + lane;
    const int k0 = warp * 32;
    const int r0 = seg[3 * si], r1 = seg[3 * si + 1], slot = seg[3 * si + 2];
    __shared__ __align__(16) float qs[128];
    __shared__ __align__(16) float ks[128];
    __shared__ float s_red[4][32];
    // verify bit 2 = FERRITE_GDN_RACEFIX: delta is handed over in its own array. In the old hand-over through s_red[0], warp 0
    // overwrites the slot with its y partial with no barrier after the other warps' read: a late warp then used y as delta.
    __shared__ float s_dl[32];
    const int racefix = verify & 4;
    verify &= 1;
    ST* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[32];
#pragma unroll
    for (int i = 0; i < 32; i++) St[i] = st_ld(Sg + (k0 + i) * 128);
    for (int r = r0; r < r1; r++) {
        qs[tid] = qbuf[(size_t)r * 2048 + hk * 128 + tid];
        ks[tid] = kbuf[(size_t)r * 2048 + hk * 128 + tid];
        const float g = gbuf[r * GDN_NV + hv], beta = bbuf[r * GDN_NV + hv];
        const float vj = (warp == 0) ? ld(act + (size_t)r * SD + 4096 + hv * 128 + j) : 0.f;
        __syncthreads();
        float kvs = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St[4 * i4]     *= g; kvs = fmaf(St[4 * i4],     k4.x, kvs);
            St[4 * i4 + 1] *= g; kvs = fmaf(St[4 * i4 + 1], k4.y, kvs);
            St[4 * i4 + 2] *= g; kvs = fmaf(St[4 * i4 + 2], k4.z, kvs);
            St[4 * i4 + 3] *= g; kvs = fmaf(St[4 * i4 + 3], k4.w, kvs);
        }
        s_red[warp][lane] = kvs;
        __syncthreads();
        if (warp == 0) {
            const float tot_kvs = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            const float delta = (vj - tot_kvs) * beta;
            s_red[0][lane] = delta; s_dl[lane] = delta;
            if (dbuf) dbuf[(size_t)r * GDN_VDIM + hv * 128 + j] = delta;
        }
        __syncthreads();
        const float delta = racefix ? s_dl[lane] : s_red[0][lane];
        float y = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4), q4 = lds4v(qs + k0 + 4 * i4);
            St[4 * i4]     = fmaf(k4.x, delta, St[4 * i4]);     y = fmaf(St[4 * i4],     q4.x, y);
            St[4 * i4 + 1] = fmaf(k4.y, delta, St[4 * i4 + 1]); y = fmaf(St[4 * i4 + 1], q4.y, y);
            St[4 * i4 + 2] = fmaf(k4.z, delta, St[4 * i4 + 2]); y = fmaf(St[4 * i4 + 2], q4.z, y);
            St[4 * i4 + 3] = fmaf(k4.w, delta, St[4 * i4 + 3]); y = fmaf(St[4 * i4 + 3], q4.w, y);
        }
        s_red[warp][lane] = y;
        __syncthreads();
        if (warp == 0) {
            const float tot_y = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            ybuf[(size_t)r * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(tot_y);
        }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 32; i++) st_st(Sg + (k0 + i) * 128, St[i]);
    }
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_scan_k4_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, float* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    gdn_scan_k4_impl<float>(act, qbuf, kbuf, gbuf, bbuf, state, seg, dbuf, ybuf, verify);
}
// 8-warp 128B-coalesced __half2 GDN scan (2 contiguous cols/lane -> full 128B cache lines, 32 regs/thread, 0 spills!). grid (32, 2 * nseg) x 256.
static __device__ __forceinline__ void gdn_scan_h16_v2_impl(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, __half* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        const float* __restrict__ pgbuf, const float* __restrict__ pdbuf, const float* __restrict__ pkbuf,
        const int* __restrict__ pend) {
    // verify: bit 0 = speculative pass (state not stored), bit 1 = FERRITE_GDN_ROWROUND (state takes its stored FP16 value after every token)
    const int rowround = verify & 2;
    // bit 2 = FERRITE_GDN_RACEFIX (see gdn_scan_k4_impl)
    const int racefix = verify & 4;
    __shared__ float s_dl0[32], s_dl1[32];
    verify &= 1;
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int half = blockIdx.y & 1, si = blockIdx.y >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j2 = half * 64 + lane * 2;
    const int k0 = warp * 16;
    const int r0 = seg[3 * si], r1 = seg[3 * si + 1], slot = seg[3 * si + 2];
    __shared__ __align__(16) float qs[128];
    __shared__ __align__(16) float ks[128];
    __shared__ float s_red0[8][32], s_red1[8][32];
    __half* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j2;
    float St0[16], St1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(Sg + (k0 + i) * 128);
        const float2 f2 = __half22float2(h2);
        St0[i] = f2.x; St1[i] = f2.y;
    }
    if (pend) {
        const int pr0 = pend[2 * slot], pn = pend[2 * slot + 1];
        if (pn > 0) {
            for (int r = pr0; r < pr0 + pn; r++) {
                if (tid < 128) ks[tid] = pkbuf[(size_t)r * 2048 + hk * 128 + tid];
                const float g = pgbuf[r * GDN_NV + hv];
                const float2 dj = *reinterpret_cast<const float2*>(pdbuf + (size_t)r * GDN_VDIM + hv * 128 + j2);
                __syncthreads();
#pragma unroll
                for (int i4 = 0; i4 < 4; i4++) {
                    const float4 k4 = lds4v(ks + k0 + 4 * i4);
                    St0[4 * i4]     = fmaf(k4.x, dj.x, St0[4 * i4] * g);     St1[4 * i4]     = fmaf(k4.x, dj.y, St1[4 * i4] * g);
                    St0[4 * i4 + 1] = fmaf(k4.y, dj.x, St0[4 * i4 + 1] * g); St1[4 * i4 + 1] = fmaf(k4.y, dj.y, St1[4 * i4 + 1] * g);
                    St0[4 * i4 + 2] = fmaf(k4.z, dj.x, St0[4 * i4 + 2] * g); St1[4 * i4 + 2] = fmaf(k4.z, dj.y, St1[4 * i4 + 2] * g);
                    St0[4 * i4 + 3] = fmaf(k4.w, dj.x, St0[4 * i4 + 3] * g); St1[4 * i4 + 3] = fmaf(k4.w, dj.y, St1[4 * i4 + 3] * g);
                }
                if (rowround) {
#pragma unroll
                    for (int i = 0; i < 16; i++) { const float2 f2 = __half22float2(__floats2half2_rn(St0[i], St1[i])); St0[i] = f2.x; St1[i] = f2.y; }
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 16; i++) {
                *reinterpret_cast<__half2*>(Sg + (k0 + i) * 128) = __floats2half2_rn(St0[i], St1[i]);
            }
        }
    }
    for (int r = r0; r < r1; r++) {
        if (tid < 128) qs[tid] = qbuf[(size_t)r * 2048 + hk * 128 + tid];
        else           ks[tid - 128] = kbuf[(size_t)r * 2048 + hk * 128 + (tid - 128)];
        const float g = gbuf[r * GDN_NV + hv], beta = bbuf[r * GDN_NV + hv];
        float vj0 = 0.f, vj1 = 0.f;
        if (warp == 0) {
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(act + (size_t)r * SD + 4096 + hv * 128 + j2);
            const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vp));
            vj0 = vf.x; vj1 = vf.y;
        }
        __syncthreads();
        float kvs0 = 0.f, kvs1 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St0[4 * i4]     *= g; kvs0 = fmaf(St0[4 * i4],     k4.x, kvs0); St1[4 * i4]     *= g; kvs1 = fmaf(St1[4 * i4],     k4.x, kvs1);
            St0[4 * i4 + 1] *= g; kvs0 = fmaf(St0[4 * i4 + 1], k4.y, kvs0); St1[4 * i4 + 1] *= g; kvs1 = fmaf(St1[4 * i4 + 1], k4.y, kvs1);
            St0[4 * i4 + 2] *= g; kvs0 = fmaf(St0[4 * i4 + 2], k4.z, kvs0); St1[4 * i4 + 2] *= g; kvs1 = fmaf(St1[4 * i4 + 2], k4.z, kvs1);
            St0[4 * i4 + 3] *= g; kvs0 = fmaf(St0[4 * i4 + 3], k4.w, kvs0); St1[4 * i4 + 3] *= g; kvs1 = fmaf(St1[4 * i4 + 3], k4.w, kvs1);
        }
        s_red0[warp][lane] = kvs0;
        s_red1[warp][lane] = kvs1;
        __syncthreads();
        if (warp == 0) {
            float tk0 = 0.f, tk1 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { tk0 += s_red0[w][lane]; tk1 += s_red1[w][lane]; }
            const float d0 = (vj0 - tk0) * beta, d1 = (vj1 - tk1) * beta;
            s_red0[0][lane] = d0; s_red1[0][lane] = d1;
            s_dl0[lane] = d0; s_dl1[lane] = d1;
            if (dbuf) *reinterpret_cast<float2*>(dbuf + (size_t)r * GDN_VDIM + hv * 128 + j2) = make_float2(d0, d1);
        }
        __syncthreads();
        const float d0 = racefix ? s_dl0[lane] : s_red0[0][lane], d1 = racefix ? s_dl1[lane] : s_red1[0][lane];
        float y0 = 0.f, y1 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4), q4 = lds4v(qs + k0 + 4 * i4);
            St0[4 * i4]     = fmaf(k4.x, d0, St0[4 * i4]);     y0 = fmaf(St0[4 * i4],     q4.x, y0);
            St0[4 * i4 + 1] = fmaf(k4.y, d0, St0[4 * i4 + 1]); y0 = fmaf(St0[4 * i4 + 1], q4.y, y0);
            St0[4 * i4 + 2] = fmaf(k4.z, d0, St0[4 * i4 + 2]); y0 = fmaf(St0[4 * i4 + 2], q4.z, y0);
            St0[4 * i4 + 3] = fmaf(k4.w, d0, St0[4 * i4 + 3]); y0 = fmaf(St0[4 * i4 + 3], q4.w, y0);
            St1[4 * i4]     = fmaf(k4.x, d1, St1[4 * i4]);     y1 = fmaf(St1[4 * i4],     q4.x, y1);
            St1[4 * i4 + 1] = fmaf(k4.y, d1, St1[4 * i4 + 1]); y1 = fmaf(St1[4 * i4 + 1], q4.y, y1);
            St1[4 * i4 + 2] = fmaf(k4.z, d1, St1[4 * i4 + 2]); y1 = fmaf(St1[4 * i4 + 2], q4.z, y1);
            St1[4 * i4 + 3] = fmaf(k4.w, d1, St1[4 * i4 + 3]); y1 = fmaf(St1[4 * i4 + 3], q4.w, y1);
        }
        s_red0[warp][lane] = y0;
        s_red1[warp][lane] = y1;
        __syncthreads();
        if (warp == 0) {
            float ty0 = 0.f, ty1 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { ty0 += s_red0[w][lane]; ty1 += s_red1[w][lane]; }
            *reinterpret_cast<uint32_t*>(ybuf + (size_t)r * GDN_VDIM + hv * 128 + j2) = pk2(ty0, ty1);
        }
        if (rowround && r + 1 < r1) {
#pragma unroll
            for (int i = 0; i < 16; i++) { const float2 f2 = __half22float2(__floats2half2_rn(St0[i], St1[i])); St0[i] = f2.x; St1[i] = f2.y; }
        }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            *reinterpret_cast<__half2*>(Sg + (k0 + i) * 128) = __floats2half2_rn(St0[i], St1[i]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 2) gdn_scan_k4_h16_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, __half* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify) { PDL_ENTRY
    gdn_scan_h16_v2_impl(act, qbuf, kbuf, gbuf, bbuf, state, seg, dbuf, ybuf, verify, nullptr, nullptr, nullptr, nullptr);
}

// ---------------- Fused Lazy-Commit + Zero-Spill 4-Warp GDN Scan (2026-12-12) ----------------
// Loads Sg[slot] ONCE, replays pending committed rows from pass t-1 in registers, writes Sg[slot] ONCE,
// then runs pass t's speculative scan in the SAME registers (saves 4.0 GB/pass at C=64, 100% bit-exact!).
// grid (32, 4 * nseg) x 128.
template <typename ST>
static __device__ __forceinline__ void gdn_lazy_scan_k4_impl(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, ST* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        const float* __restrict__ pgbuf, const float* __restrict__ pdbuf, const float* __restrict__ pkbuf,
        const int* __restrict__ pend) {
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int qtr = blockIdx.y & 3, si = blockIdx.y >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = qtr * 32 + lane;
    const int k0 = warp * 32;
    const int r0 = seg[3 * si], r1 = seg[3 * si + 1], slot = seg[3 * si + 2];
    __shared__ __align__(16) float qs[128];
    __shared__ __align__(16) float ks[128];
    __shared__ float s_red[4][32];
    // verify bit 2 = FERRITE_GDN_RACEFIX: delta is handed over in its own array. In the old hand-over through s_red[0], warp 0
    // overwrites the slot with its y partial with no barrier after the other warps' read: a late warp then used y as delta.
    __shared__ float s_dl[32];
    const int racefix = verify & 4;
    verify &= 1;
    ST* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[32];
#pragma unroll
    for (int i = 0; i < 32; i++) St[i] = st_ld(Sg + (k0 + i) * 128);
    const int pr0 = pend[2 * slot], pn = pend[2 * slot + 1];
    if (pn > 0) {
        for (int r = pr0; r < pr0 + pn; r++) {
            ks[tid] = pkbuf[(size_t)r * 2048 + hk * 128 + tid];
            const float g = pgbuf[r * GDN_NV + hv];
            const float dj = pdbuf[(size_t)r * GDN_VDIM + hv * 128 + j];
            __syncthreads();
#pragma unroll
            for (int i4 = 0; i4 < 8; i4++) {
                const float4 k4 = lds4v(ks + k0 + 4 * i4);
                St[4 * i4]     = fmaf(k4.x, dj, St[4 * i4] * g);
                St[4 * i4 + 1] = fmaf(k4.y, dj, St[4 * i4 + 1] * g);
                St[4 * i4 + 2] = fmaf(k4.z, dj, St[4 * i4 + 2] * g);
                St[4 * i4 + 3] = fmaf(k4.w, dj, St[4 * i4 + 3] * g);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 32; i++) st_st(Sg + (k0 + i) * 128, St[i]);
    }
    for (int r = r0; r < r1; r++) {
        qs[tid] = qbuf[(size_t)r * 2048 + hk * 128 + tid];
        ks[tid] = kbuf[(size_t)r * 2048 + hk * 128 + tid];
        const float g = gbuf[r * GDN_NV + hv], beta = bbuf[r * GDN_NV + hv];
        const float vj = (warp == 0) ? ld(act + (size_t)r * SD + 4096 + hv * 128 + j) : 0.f;
        __syncthreads();
        float kvs = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St[4 * i4]     *= g; kvs = fmaf(St[4 * i4],     k4.x, kvs);
            St[4 * i4 + 1] *= g; kvs = fmaf(St[4 * i4 + 1], k4.y, kvs);
            St[4 * i4 + 2] *= g; kvs = fmaf(St[4 * i4 + 2], k4.z, kvs);
            St[4 * i4 + 3] *= g; kvs = fmaf(St[4 * i4 + 3], k4.w, kvs);
        }
        s_red[warp][lane] = kvs;
        __syncthreads();
        if (warp == 0) {
            const float tot_kvs = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            const float delta = (vj - tot_kvs) * beta;
            s_red[0][lane] = delta; s_dl[lane] = delta;
            if (dbuf) dbuf[(size_t)r * GDN_VDIM + hv * 128 + j] = delta;
        }
        __syncthreads();
        const float delta = racefix ? s_dl[lane] : s_red[0][lane];
        float y = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4), q4 = lds4v(qs + k0 + 4 * i4);
            St[4 * i4]     = fmaf(k4.x, delta, St[4 * i4]);     y = fmaf(St[4 * i4],     q4.x, y);
            St[4 * i4 + 1] = fmaf(k4.y, delta, St[4 * i4 + 1]); y = fmaf(St[4 * i4 + 1], q4.y, y);
            St[4 * i4 + 2] = fmaf(k4.z, delta, St[4 * i4 + 2]); y = fmaf(St[4 * i4 + 2], q4.z, y);
            St[4 * i4 + 3] = fmaf(k4.w, delta, St[4 * i4 + 3]); y = fmaf(St[4 * i4 + 3], q4.w, y);
        }
        s_red[warp][lane] = y;
        __syncthreads();
        if (warp == 0) {
            const float tot_y = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            ybuf[(size_t)r * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(tot_y);
        }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 32; i++) st_st(Sg + (k0 + i) * 128, St[i]);
    }
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_lazy_scan_k4_b(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, float* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        const float* __restrict__ pgbuf, const float* __restrict__ pdbuf, const float* __restrict__ pkbuf,
        const int* __restrict__ pend) { PDL_ENTRY
    gdn_lazy_scan_k4_impl<float>(act, qbuf, kbuf, gbuf, bbuf, state, seg, dbuf, ybuf, verify, pgbuf, pdbuf, pkbuf, pend);
}
extern "C" __global__ void __launch_bounds__(256, 2) gdn_lazy_scan_k4_h16_b(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, __half* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        const float* __restrict__ pgbuf, const float* __restrict__ pdbuf, const float* __restrict__ pkbuf,
        const int* __restrict__ pend) { PDL_ENTRY
    gdn_scan_h16_v2_impl(act, qbuf, kbuf, gbuf, bbuf, state, seg, dbuf, ybuf, verify, pgbuf, pdbuf, pkbuf, pend);
}

// ---------------- Blocked Multi-Query FlashAttention-2 Prefill & Batched Decode (dense causal, Br=8, Bc=32, 0-spill) ----------------
// 8 warps = 4 query-pairs x 2 D/K halves: each warp holds Q[:, 0..127] or Q[:, 128..255] (32 regs)
// and O[:, 0..127] or O[:, 128..255] (64 regs) -> 0 spills, 8x KV reuse, 100% full m16n8k16 MMA!
__device__ __forceinline__ void attn_tc_fa8_impl(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        bf16* __restrict__ gated, int r0, int r_end) {
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);                     // 16 KiB
    bf16* sV = sK + ATK * 256;                                   // 16 KiB
    float* sSc = reinterpret_cast<float*>(dsm + 32768);          // 4 pairs * 32 * 16 * 4 = 8 KiB -> total 40 KiB
    const int kh = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pair = warp >> 1, h2 = warp & 1;                   // pair in 0..3, h2 in 0..1 (K/D half)
    const int rA = r0 + pair * 2, rB = rA + 1;
    const bool vA = rA < r_end, vB = rB < r_end;
    const int posA = vA ? rpos[rA] : -1, posB = vB ? rpos[rB] : -1;
    const int r_last = min(r0 + 7, r_end - 1);
    const int max_end = rpos[r_last] + 1;
    const int sl0 = rslot[r0];
    const bf16* kc = kcache + (size_t)sl0 * maxpos * 512;
    const bf16* vc = vcache + (size_t)sl0 * maxpos * 512;
    uint32_t qa[8][4];
    {
        const uint32_t* qA = vA ? (const uint32_t*)(q + (size_t)rA * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
        const uint32_t* qB = vB ? (const uint32_t*)(q + (size_t)rB * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = vA ? qA[ks * 8 + t4]     : 0u;
            qa[ks][1] = vB ? qB[ks * 8 + t4]     : 0u;
            qa[ks][2] = vA ? qA[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = vB ? qB[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    auto load_tile = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, max_end - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 256) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const size_t off = ((size_t)(c0 + kk) * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float* mySc = sSc + (pair * 32 + lane) * 16;
    if (max_end > 0) load_tile(sK, kc, 0);
    for (int c0 = 0; c0 < max_end; c0 += ATK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tile(sV, vc, c0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        if (h2 == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                mySc[nt * 4 + 0] = sc[nt][0]; mySc[nt * 4 + 1] = sc[nt][1];
                mySc[nt * 4 + 2] = sc[nt][2]; mySc[nt * 4 + 3] = sc[nt][3];
            }
        }
        __syncthreads();
        uint32_t pa[2][4];
        float alA = 1.f, alB = 1.f;
        if (h2 == 0) {
            float sA[4][2], sB[4][2];
            float mcA = -INFINITY, mcB = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int col = c0 + nt * 8 + 2 * t4;
                sA[nt][0] = (col     <= posA) ? (sc[nt][0] + mySc[nt * 4 + 0]) * 0.0625f : -INFINITY;
                sA[nt][1] = (col + 1 <= posA) ? (sc[nt][1] + mySc[nt * 4 + 1]) * 0.0625f : -INFINITY;
                sB[nt][0] = (col     <= posB) ? (sc[nt][2] + mySc[nt * 4 + 2]) * 0.0625f : -INFINITY;
                sB[nt][1] = (col + 1 <= posB) ? (sc[nt][3] + mySc[nt * 4 + 3]) * 0.0625f : -INFINITY;
                mcA = fmaxf(mcA, fmaxf(sA[nt][0], sA[nt][1]));
                mcB = fmaxf(mcB, fmaxf(sB[nt][0], sB[nt][1]));
            }
            mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 1)); mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 2));
            mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 1)); mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 2));
            const bool a_has = mcA > -1e30f, b_has = mcB > -1e30f;
            const float mnA = a_has ? fmaxf(mA, mcA) : mA; alA = a_has ? __expf(mA - mnA) : 1.f;
            const float mnB = b_has ? fmaxf(mB, mcB) : mB; alB = b_has ? __expf(mB - mnB) : 1.f;
            float psA = 0.f, psB = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const float pA0 = a_has ? __expf(sA[2 * ks][0]     - mnA) : 0.f, pA1 = a_has ? __expf(sA[2 * ks][1]     - mnA) : 0.f;
                const float pA2 = a_has ? __expf(sA[2 * ks + 1][0] - mnA) : 0.f, pA3 = a_has ? __expf(sA[2 * ks + 1][1] - mnA) : 0.f;
                const float pB0 = b_has ? __expf(sB[2 * ks][0]     - mnB) : 0.f, pB1 = b_has ? __expf(sB[2 * ks][1]     - mnB) : 0.f;
                const float pB2 = b_has ? __expf(sB[2 * ks + 1][0] - mnB) : 0.f, pB3 = b_has ? __expf(sB[2 * ks + 1][1] - mnB) : 0.f;
                pa[ks][0] = pk2(pA0, pA1); pa[ks][1] = pk2(pB0, pB1);
                pa[ks][2] = pk2(pA2, pA3); pa[ks][3] = pk2(pB2, pB3);
                psA += pA0 + pA1 + pA2 + pA3;
                psB += pB0 + pB1 + pB2 + pB3;
            }
            psA += __shfl_xor_sync(0xffffffffu, psA, 1); psA += __shfl_xor_sync(0xffffffffu, psA, 2);
            psB += __shfl_xor_sync(0xffffffffu, psB, 1); psB += __shfl_xor_sync(0xffffffffu, psB, 2);
            if (a_has) { lA = lA * alA + psA; mA = mnA; }
            if (b_has) { lB = lB * alB + psB; mB = mnB; }
            uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
            myPa[0] = pa[0][0]; myPa[1] = pa[0][1]; myPa[2] = pa[0][2]; myPa[3] = pa[0][3];
            myPa[4] = pa[1][0]; myPa[5] = pa[1][1]; myPa[6] = pa[1][2]; myPa[7] = pa[1][3];
            mySc[8] = alA; mySc[9] = alB;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c0 + ATK < max_end) load_tile(sK, kc, c0 + ATK);
        if (h2 == 1) {
            const uint32_t* myPa = reinterpret_cast<const uint32_t*>(mySc);
            pa[0][0] = myPa[0]; pa[0][1] = myPa[1]; pa[0][2] = myPa[2]; pa[0][3] = myPa[3];
            pa[1][0] = myPa[4]; pa[1][1] = myPa[5]; pa[1][2] = myPa[6]; pa[1][3] = myPa[7];
            alA = mySc[8]; alB = mySc[9];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1));
            }
        }
    }
    if (h2 == 0) { mySc[10] = 1.0f / lA; mySc[11] = 1.0f / lB; }
    __syncthreads();
    const float invA = mySc[10], invB = mySc[11];
    const int h = kh * ATTN_QPKV + g;
    if (vA) {
        const bf16* qgr = qg + (size_t)rA * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rA * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][0] * invA) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][1] * invA) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
    if (vB) {
        const bf16* qgr = qg + (size_t)rB * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rB * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][2] * invB) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][3] * invB) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) attn_tc_fa8(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        bf16* __restrict__ gated, int r_start, int r_end) { PDL_ENTRY
    attn_tc_fa8_impl(q, kcache, vcache, qg, rpos, rslot, maxpos, gated, r_start + (int)blockIdx.y * 8, r_end);
}
// Single-launch batched multi-segment FlashAttention-2 for concurrent decode/verify (each seg len <= 8). grid (2, nseg) x 256, 40 KiB smem.
extern "C" __global__ void __launch_bounds__(256, 1) attn_tc_fa8_seg(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        bf16* __restrict__ gated, const int* __restrict__ seg) { PDL_ENTRY
    const int si = blockIdx.y;
    const int r0 = seg[3 * si], r_end = seg[3 * si + 1];
    if (r0 < r_end) attn_tc_fa8_impl(q, kcache, vcache, qg, rpos, rslot, maxpos, gated, r0, r_end);
}


// ---------------- Bit-Exact Union-Masked QSA-Flash (Br=8, Bc=32, 0-spill, 56 KiB SMEM, Parallel rA/rB Softmax) ----------------
// 8 warps = 4 query-pairs x 2 D/K halves: 0 spills, lock-free 8192-slot union hash table (reuses sK+sV),
// deterministic ascending bitonic sort of u_ent (sequential KV cache reads, zero minidx SMEM!),
// parallel rA (h2==0) / rB (h2==1) softmax (all 8 warps active, zero idle warps!).
extern "C" __global__ void __launch_bounds__(256, 1) attn_tc_qsa_union8(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        const int* __restrict__ sel, const int* __restrict__ ncomp, bf16* __restrict__ gated, int r_start, int r_end) { PDL_ENTRY
    const int udet = r_end >> 30; r_end &= 0x3fffffff;
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);                     // 16 KiB
    bf16* sV = sK + ATK * 256;                                   // 16 KiB
    uint32_t* u_ent = reinterpret_cast<uint32_t*>(dsm + 32768);  // 16 KiB (4096 * 4B)
    float* sSc = reinterpret_cast<float*>(dsm + 49152);          // 8 KiB (sScA 4 KiB + sScB 4 KiB) -> total 56 KiB
    __shared__ uint32_t sU;
    const int kh = blockIdx.y, r0 = r_start + (int)blockIdx.x * 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pair = warp >> 1, h2 = warp & 1;
    const int nq = min(8, r_end - r0);
    const int rA = r0 + pair * 2, rB = rA + 1;
    const bool vA = rA < r_end, vB = rB < r_end;
    const bool vMe = h2 == 0 ? vA : vB;
    const int posMe = vMe ? rpos[h2 == 0 ? rA : rB] : -1;
    const int compMe = vMe ? ncomp[h2 == 0 ? rA : rB] : 0;
    const uint32_t bitMe = 1u << (pair * 2 + h2);
    const int sl0 = rslot[r0];
    const bf16* kc = kcache + (size_t)sl0 * maxpos * 512;
    const bf16* vc = vcache + (size_t)sl0 * maxpos * 512;
    uint32_t* htab = reinterpret_cast<uint32_t*>(dsm);
    for (int i = tid; i < 8192; i += 256) htab[i] = 0xFFFFFFFFu;
    if (tid == 0) sU = 0u;
    __syncthreads();
    const int tot_sel = nq * 512;
    for (int idx = tid; idx < tot_sel; idx += 256) {
        const int qi = idx >> 9, bi = idx & 511;
        const uint32_t blk = (uint32_t)sel[(size_t)(r0 + qi) * 512 + bi];
        const uint32_t tag = blk << 8, bit = 1u << qi;
        uint32_t s = (blk * 2654435761u) & 8191u;
        while (true) {
            const uint32_t cur = htab[s];
            if ((cur & 0xFFFFFF00u) == tag) { atomicOr(&htab[s], bit); break; }
            if (cur == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&htab[s], 0xFFFFFFFFu, tag | bit);
                if (old == 0xFFFFFFFFu) break;
                if ((old & 0xFFFFFF00u) == tag) { atomicOr(&htab[s], bit); break; }
            }
            s = (s + 1u) & 8191u;
        }
    }
    __syncthreads();
    for (int i = tid; i < 8192; i += 256) {
        const uint32_t e = htab[i];
        if (e != 0xFFFFFFFFu) { u_ent[atomicAdd(&sU, 1u)] = e; }
    }
    __syncthreads();
    const int U = (int)sU;
    if (udet && U > 1) {
        int N = 1;
        while (N < U) N <<= 1;
        for (int i = U + tid; i < N; i += 256) u_ent[i] = 0xFFFFFFFFu;
        __syncthreads();
        const int halfN = N >> 1;
        for (int k = 2; k <= N; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int idx = tid; idx < halfN; idx += 256) {
                    const int pos = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                    const int ixj = pos | j;
                    const uint32_t a = u_ent[pos], b = u_ent[ixj];
                    const bool asc = ((pos & k) == 0);
                    if ((a > b) == asc) { u_ent[pos] = b; u_ent[ixj] = a; }
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();
    uint32_t qa[8][4];
    {
        const uint32_t* qA = vA ? (const uint32_t*)(q + (size_t)rA * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
        const uint32_t* qB = vB ? (const uint32_t*)(q + (size_t)rB * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = vA ? qA[ks * 8 + t4]     : 0u;
            qa[ks][1] = vB ? qB[ks * 8 + t4]     : 0u;
            qa[ks][2] = vA ? qA[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = vB ? qB[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mMe = -INFINITY, lMe = 0.f;
    float* sScA = sSc + (pair * 32 + lane) * 8;
    float* sScB = sSc + 1024 + (pair * 32 + lane) * 8;
    float* mySc = h2 == 0 ? sScA : sScB;
    float* otSc = h2 == 0 ? sScB : sScA;
    auto load_union = [&](bf16* smem, const bf16* gbase, int b0) {
        const int nb = min(8, U - b0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 256) {
            const int kk = i >> 5, pc = i & 31, bi = kk >> 2;
            const bool v = bi < nb;
            const int key = v ? (int)((u_ent[b0 + bi] >> 8) * 4u + (uint32_t)(kk & 3)) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (U > 0) load_union(sK, kc, 0);
    for (int b0 = 0; b0 < U; b0 += 8) {
        const int nb = min(8, U - b0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_union(sV, vc, b0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        // Exchange half-sums: h2==0 sends rB to sScB, h2==1 sends rA to sScA
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            otSc[nt * 2 + 0] = h2 == 0 ? sc[nt][2] : sc[nt][0];
            otSc[nt * 2 + 1] = h2 == 0 ? sc[nt][3] : sc[nt][1];
        }
        __syncthreads();
        // Parallel softmax: h2==0 handles rA, h2==1 handles rB simultaneously!
        float sMe[4][2], mc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int bi = nt * 2 + (t4 >> 1);
            const uint32_t bm = bi < nb ? (u_ent[b0 + bi] & 0xFFu) : 0u;
            const bool ok = vMe && ((bm & bitMe) != 0u);
            const float x0 = h2 == 0 ? sc[nt][0] : sc[nt][2];
            const float x1 = h2 == 0 ? sc[nt][1] : sc[nt][3];
            sMe[nt][0] = ok ? (x0 + mySc[nt * 2 + 0]) * 0.0625f : -INFINITY;
            sMe[nt][1] = ok ? (x1 + mySc[nt * 2 + 1]) * 0.0625f : -INFINITY;
            mc = fmaxf(mc, fmaxf(sMe[nt][0], sMe[nt][1]));
        }
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        const bool has = mc > -1e30f;
        const float mn = has ? fmaxf(mMe, mc) : mMe;
        const float alMe = has ? __expf(mMe - mn) : 1.f;
        uint32_t pMe[4];
        float ps = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const float p0 = has ? __expf(sMe[2 * ks][0]     - mn) : 0.f;
            const float p1 = has ? __expf(sMe[2 * ks][1]     - mn) : 0.f;
            const float p2 = has ? __expf(sMe[2 * ks + 1][0] - mn) : 0.f;
            const float p3 = has ? __expf(sMe[2 * ks + 1][1] - mn) : 0.f;
            pMe[ks * 2 + 0] = pk2(p0, p1);
            pMe[ks * 2 + 1] = pk2(p2, p3);
            ps += p0 + p1 + p2 + p3;
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (has) { lMe = lMe * alMe + ps; mMe = mn; }
        uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
        myPa[0] = pMe[0]; myPa[1] = pMe[1]; myPa[2] = pMe[2]; myPa[3] = pMe[3];
        mySc[4] = alMe;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b0 + 8 < U) load_union(sK, kc, b0 + 8);
        const uint32_t* otPa = reinterpret_cast<const uint32_t*>(otSc);
        uint32_t pa[2][4];
        const float alA = h2 == 0 ? alMe : otSc[4];
        const float alB = h2 == 0 ? otSc[4] : alMe;
        if (h2 == 0) {
            pa[0][0] = pMe[0];  pa[0][1] = otPa[0]; pa[0][2] = pMe[1];  pa[0][3] = otPa[1];
            pa[1][0] = pMe[2];  pa[1][1] = otPa[2]; pa[1][2] = pMe[3];  pa[1][3] = otPa[3];
        } else {
            pa[0][0] = otPa[0]; pa[0][1] = pMe[0];  pa[0][2] = otPa[1]; pa[0][3] = pMe[1];
            pa[1][0] = otPa[2]; pa[1][1] = pMe[2];  pa[1][2] = otPa[3]; pa[1][3] = pMe[3];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    const int min_tail = 4 * ncomp[r0];
    const int max_end = rpos[r0 + nq - 1] + 1;
    const int tail_loMe = 4 * compMe;
    auto load_tail = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, max_end - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 256) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const size_t off = ((size_t)(c0 + kk) * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    __syncthreads();
    if (min_tail < max_end) load_tail(sK, kc, min_tail);
    for (int c0 = min_tail; c0 < max_end; c0 += ATK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tail(sV, vc, c0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            otSc[nt * 2 + 0] = h2 == 0 ? sc[nt][2] : sc[nt][0];
            otSc[nt * 2 + 1] = h2 == 0 ? sc[nt][3] : sc[nt][1];
        }
        __syncthreads();
        float sMe[4][2], mc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int col = c0 + nt * 8 + 2 * t4;
            const float x0 = h2 == 0 ? sc[nt][0] : sc[nt][2];
            const float x1 = h2 == 0 ? sc[nt][1] : sc[nt][3];
            sMe[nt][0] = (vMe && col     >= tail_loMe && col     <= posMe) ? (x0 + mySc[nt * 2 + 0]) * 0.0625f : -INFINITY;
            sMe[nt][1] = (vMe && col + 1 >= tail_loMe && col + 1 <= posMe) ? (x1 + mySc[nt * 2 + 1]) * 0.0625f : -INFINITY;
            mc = fmaxf(mc, fmaxf(sMe[nt][0], sMe[nt][1]));
        }
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        const bool has = mc > -1e30f;
        const float mn = has ? fmaxf(mMe, mc) : mMe;
        const float alMe = has ? __expf(mMe - mn) : 1.f;
        uint32_t pMe[4];
        float ps = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const float p0 = has ? __expf(sMe[2 * ks][0]     - mn) : 0.f;
            const float p1 = has ? __expf(sMe[2 * ks][1]     - mn) : 0.f;
            const float p2 = has ? __expf(sMe[2 * ks + 1][0] - mn) : 0.f;
            const float p3 = has ? __expf(sMe[2 * ks + 1][1] - mn) : 0.f;
            pMe[ks * 2 + 0] = pk2(p0, p1);
            pMe[ks * 2 + 1] = pk2(p2, p3);
            ps += p0 + p1 + p2 + p3;
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (has) { lMe = lMe * alMe + ps; mMe = mn; }
        uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
        myPa[0] = pMe[0]; myPa[1] = pMe[1]; myPa[2] = pMe[2]; myPa[3] = pMe[3];
        mySc[4] = alMe;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c0 + ATK < max_end) load_tail(sK, kc, c0 + ATK);
        const uint32_t* otPa = reinterpret_cast<const uint32_t*>(otSc);
        uint32_t pa[2][4];
        const float alA = h2 == 0 ? alMe : otSc[4];
        const float alB = h2 == 0 ? otSc[4] : alMe;
        if (h2 == 0) {
            pa[0][0] = pMe[0];  pa[0][1] = otPa[0]; pa[0][2] = pMe[1];  pa[0][3] = otPa[1];
            pa[1][0] = pMe[2];  pa[1][1] = otPa[2]; pa[1][2] = pMe[3];  pa[1][3] = otPa[3];
        } else {
            pa[0][0] = otPa[0]; pa[0][1] = pMe[0];  pa[0][2] = otPa[1]; pa[0][3] = pMe[1];
            pa[1][0] = otPa[2]; pa[1][1] = pMe[2];  pa[1][2] = otPa[3]; pa[1][3] = pMe[3];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    __syncthreads();
    mySc[5] = 1.0f / lMe;
    __syncthreads();
    const float invA = sScA[5], invB = sScB[5];
    const int h = kh * ATTN_QPKV + g;
    if (vA) {
        const bf16* qgr = qg + (size_t)rA * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rA * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][0] * invA) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][1] * invA) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
    if (vB) {
        const bf16* qgr = qg + (size_t)rB * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rB * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][2] * invB) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][3] * invB) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
}
// FERRITE_QSA_U8P=1 (opt-pre): attn_tc_qsa_union8 with two K/V buffer pairs (tile t+1 streams during tile t), same arithmetic
extern "C" __global__ void __launch_bounds__(256, 1) attn_tc_qsa_union8p(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        const int* __restrict__ sel, const int* __restrict__ ncomp, bf16* __restrict__ gated, int r_start, int r_end) { PDL_ENTRY
    const int udet = r_end >> 30; r_end &= 0x3fffffff;
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);                     // 16 KiB
    bf16* sV = sK + ATK * 256;                                   // 16 KiB
    uint32_t* u_ent = reinterpret_cast<uint32_t*>(dsm + 32768);  // 16 KiB (4096 * 4B)
    float* sSc = reinterpret_cast<float*>(dsm + 49152);          // 8 KiB (sScA 4 KiB + sScB 4 KiB)
    bf16* sK1 = reinterpret_cast<bf16*>(dsm + 57344);            // second K/V buffer pair -> total 88 KiB
    bf16* sV1 = sK1 + ATK * 256;
    __shared__ uint32_t sU;
    const int kh = blockIdx.y, r0 = r_start + (int)blockIdx.x * 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pair = warp >> 1, h2 = warp & 1;
    const int nq = min(8, r_end - r0);
    const int rA = r0 + pair * 2, rB = rA + 1;
    const bool vA = rA < r_end, vB = rB < r_end;
    const bool vMe = h2 == 0 ? vA : vB;
    const int posMe = vMe ? rpos[h2 == 0 ? rA : rB] : -1;
    const int compMe = vMe ? ncomp[h2 == 0 ? rA : rB] : 0;
    const uint32_t bitMe = 1u << (pair * 2 + h2);
    const int sl0 = rslot[r0];
    const bf16* kc = kcache + (size_t)sl0 * maxpos * 512;
    const bf16* vc = vcache + (size_t)sl0 * maxpos * 512;
    uint32_t* htab = reinterpret_cast<uint32_t*>(dsm);
    for (int i = tid; i < 8192; i += 256) htab[i] = 0xFFFFFFFFu;
    if (tid == 0) sU = 0u;
    __syncthreads();
    const int tot_sel = nq * 512;
    for (int idx = tid; idx < tot_sel; idx += 256) {
        const int qi = idx >> 9, bi = idx & 511;
        const uint32_t blk = (uint32_t)sel[(size_t)(r0 + qi) * 512 + bi];
        const uint32_t tag = blk << 8, bit = 1u << qi;
        uint32_t s = (blk * 2654435761u) & 8191u;
        while (true) {
            const uint32_t cur = htab[s];
            if ((cur & 0xFFFFFF00u) == tag) { atomicOr(&htab[s], bit); break; }
            if (cur == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&htab[s], 0xFFFFFFFFu, tag | bit);
                if (old == 0xFFFFFFFFu) break;
                if ((old & 0xFFFFFF00u) == tag) { atomicOr(&htab[s], bit); break; }
            }
            s = (s + 1u) & 8191u;
        }
    }
    __syncthreads();
    for (int i = tid; i < 8192; i += 256) {
        const uint32_t e = htab[i];
        if (e != 0xFFFFFFFFu) { u_ent[atomicAdd(&sU, 1u)] = e; }
    }
    __syncthreads();
    const int U = (int)sU;
    if (udet && U > 1) {
        int N = 1;
        while (N < U) N <<= 1;
        for (int i = U + tid; i < N; i += 256) u_ent[i] = 0xFFFFFFFFu;
        __syncthreads();
        const int halfN = N >> 1;
        for (int k = 2; k <= N; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int idx = tid; idx < halfN; idx += 256) {
                    const int pos = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
                    const int ixj = pos | j;
                    const uint32_t a = u_ent[pos], b = u_ent[ixj];
                    const bool asc = ((pos & k) == 0);
                    if ((a > b) == asc) { u_ent[pos] = b; u_ent[ixj] = a; }
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();
    uint32_t qa[8][4];
    {
        const uint32_t* qA = vA ? (const uint32_t*)(q + (size_t)rA * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
        const uint32_t* qB = vB ? (const uint32_t*)(q + (size_t)rB * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = vA ? qA[ks * 8 + t4]     : 0u;
            qa[ks][1] = vB ? qB[ks * 8 + t4]     : 0u;
            qa[ks][2] = vA ? qA[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = vB ? qB[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mMe = -INFINITY, lMe = 0.f;
    float* sScA = sSc + (pair * 32 + lane) * 8;
    float* sScB = sSc + 1024 + (pair * 32 + lane) * 8;
    float* mySc = h2 == 0 ? sScA : sScB;
    float* otSc = h2 == 0 ? sScB : sScA;
    auto load_union = [&](bf16* smem, const bf16* gbase, int b0) {
        const int nb = min(8, U - b0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 256) {
            const int kk = i >> 5, pc = i & 31, bi = kk >> 2;
            const bool v = bi < nb;
            const int key = v ? (int)((u_ent[b0 + bi] >> 8) * 4u + (uint32_t)(kk & 3)) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (U > 0) { load_union(sK, kc, 0); load_union(sV, vc, 0); }
    if (U > 8) { load_union(sK1, kc, 8); load_union(sV1, vc, 8); }
    for (int b0 = 0, tt = 0; b0 < U; b0 += 8, tt ^= 1) {
        const int nb = min(8, U - b0);
        bf16* cK = tt ? sK1 : sK;
        bf16* cV = tt ? sV1 : sV;
        if (b0 + 8 < U) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(cK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        // Exchange half-sums: h2==0 sends rB to sScB, h2==1 sends rA to sScA
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            otSc[nt * 2 + 0] = h2 == 0 ? sc[nt][2] : sc[nt][0];
            otSc[nt * 2 + 1] = h2 == 0 ? sc[nt][3] : sc[nt][1];
        }
        __syncthreads();
        // Parallel softmax: h2==0 handles rA, h2==1 handles rB simultaneously!
        float sMe[4][2], mc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int bi = nt * 2 + (t4 >> 1);
            const uint32_t bm = bi < nb ? (u_ent[b0 + bi] & 0xFFu) : 0u;
            const bool ok = vMe && ((bm & bitMe) != 0u);
            const float x0 = h2 == 0 ? sc[nt][0] : sc[nt][2];
            const float x1 = h2 == 0 ? sc[nt][1] : sc[nt][3];
            sMe[nt][0] = ok ? (x0 + mySc[nt * 2 + 0]) * 0.0625f : -INFINITY;
            sMe[nt][1] = ok ? (x1 + mySc[nt * 2 + 1]) * 0.0625f : -INFINITY;
            mc = fmaxf(mc, fmaxf(sMe[nt][0], sMe[nt][1]));
        }
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        const bool has = mc > -1e30f;
        const float mn = has ? fmaxf(mMe, mc) : mMe;
        const float alMe = has ? __expf(mMe - mn) : 1.f;
        uint32_t pMe[4];
        float ps = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const float p0 = has ? __expf(sMe[2 * ks][0]     - mn) : 0.f;
            const float p1 = has ? __expf(sMe[2 * ks][1]     - mn) : 0.f;
            const float p2 = has ? __expf(sMe[2 * ks + 1][0] - mn) : 0.f;
            const float p3 = has ? __expf(sMe[2 * ks + 1][1] - mn) : 0.f;
            pMe[ks * 2 + 0] = pk2(p0, p1);
            pMe[ks * 2 + 1] = pk2(p2, p3);
            ps += p0 + p1 + p2 + p3;
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (has) { lMe = lMe * alMe + ps; mMe = mn; }
        uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
        myPa[0] = pMe[0]; myPa[1] = pMe[1]; myPa[2] = pMe[2]; myPa[3] = pMe[3];
        mySc[4] = alMe;
        __syncthreads();
        const uint32_t* otPa = reinterpret_cast<const uint32_t*>(otSc);
        uint32_t pa[2][4];
        const float alA = h2 == 0 ? alMe : otSc[4];
        const float alB = h2 == 0 ? otSc[4] : alMe;
        if (h2 == 0) {
            pa[0][0] = pMe[0];  pa[0][1] = otPa[0]; pa[0][2] = pMe[1];  pa[0][3] = otPa[1];
            pa[1][0] = pMe[2];  pa[1][1] = otPa[2]; pa[1][2] = pMe[3];  pa[1][3] = otPa[3];
        } else {
            pa[0][0] = otPa[0]; pa[0][1] = pMe[0];  pa[0][2] = otPa[1]; pa[0][3] = pMe[1];
            pa[1][0] = otPa[2]; pa[1][1] = pMe[2];  pa[1][2] = otPa[3]; pa[1][3] = pMe[3];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(cV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
        __syncthreads();
        if (b0 + 16 < U) { load_union(cK, kc, b0 + 16); load_union(cV, vc, b0 + 16); }
    }
    const int min_tail = 4 * ncomp[r0];
    const int max_end = rpos[r0 + nq - 1] + 1;
    const int tail_loMe = 4 * compMe;
    auto load_tail = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, max_end - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 256) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const size_t off = ((size_t)(c0 + kk) * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    __syncthreads();
    if (min_tail < max_end) load_tail(sK, kc, min_tail);
    for (int c0 = min_tail; c0 < max_end; c0 += ATK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tail(sV, vc, c0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            otSc[nt * 2 + 0] = h2 == 0 ? sc[nt][2] : sc[nt][0];
            otSc[nt * 2 + 1] = h2 == 0 ? sc[nt][3] : sc[nt][1];
        }
        __syncthreads();
        float sMe[4][2], mc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            const int col = c0 + nt * 8 + 2 * t4;
            const float x0 = h2 == 0 ? sc[nt][0] : sc[nt][2];
            const float x1 = h2 == 0 ? sc[nt][1] : sc[nt][3];
            sMe[nt][0] = (vMe && col     >= tail_loMe && col     <= posMe) ? (x0 + mySc[nt * 2 + 0]) * 0.0625f : -INFINITY;
            sMe[nt][1] = (vMe && col + 1 >= tail_loMe && col + 1 <= posMe) ? (x1 + mySc[nt * 2 + 1]) * 0.0625f : -INFINITY;
            mc = fmaxf(mc, fmaxf(sMe[nt][0], sMe[nt][1]));
        }
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1));
        mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2));
        const bool has = mc > -1e30f;
        const float mn = has ? fmaxf(mMe, mc) : mMe;
        const float alMe = has ? __expf(mMe - mn) : 1.f;
        uint32_t pMe[4];
        float ps = 0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const float p0 = has ? __expf(sMe[2 * ks][0]     - mn) : 0.f;
            const float p1 = has ? __expf(sMe[2 * ks][1]     - mn) : 0.f;
            const float p2 = has ? __expf(sMe[2 * ks + 1][0] - mn) : 0.f;
            const float p3 = has ? __expf(sMe[2 * ks + 1][1] - mn) : 0.f;
            pMe[ks * 2 + 0] = pk2(p0, p1);
            pMe[ks * 2 + 1] = pk2(p2, p3);
            ps += p0 + p1 + p2 + p3;
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        if (has) { lMe = lMe * alMe + ps; mMe = mn; }
        uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
        myPa[0] = pMe[0]; myPa[1] = pMe[1]; myPa[2] = pMe[2]; myPa[3] = pMe[3];
        mySc[4] = alMe;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c0 + ATK < max_end) load_tail(sK, kc, c0 + ATK);
        const uint32_t* otPa = reinterpret_cast<const uint32_t*>(otSc);
        uint32_t pa[2][4];
        const float alA = h2 == 0 ? alMe : otSc[4];
        const float alB = h2 == 0 ? otSc[4] : alMe;
        if (h2 == 0) {
            pa[0][0] = pMe[0];  pa[0][1] = otPa[0]; pa[0][2] = pMe[1];  pa[0][3] = otPa[1];
            pa[1][0] = pMe[2];  pa[1][1] = otPa[2]; pa[1][2] = pMe[3];  pa[1][3] = otPa[3];
        } else {
            pa[0][0] = otPa[0]; pa[0][1] = pMe[0];  pa[0][2] = otPa[1]; pa[0][3] = pMe[1];
            pa[1][0] = otPa[2]; pa[1][1] = pMe[2];  pa[1][2] = otPa[3]; pa[1][3] = pMe[3];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    __syncthreads();
    mySc[5] = 1.0f / lMe;
    __syncthreads();
    const float invA = sScA[5], invB = sScB[5];
    const int h = kh * ATTN_QPKV + g;
    if (vA) {
        const bf16* qgr = qg + (size_t)rA * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rA * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][0] * invA) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][1] * invA) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
    if (vB) {
        const bf16* qgr = qg + (size_t)rB * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rB * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][2] * invB) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][3] * invB) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
}

// Br=16 QSA Union FlashAttention (512 threads = 16 warps/SM, L2-pinned grid (ceil(n/16), 2), pipelined local tail!).
// Cuts local-tail KV traffic 2x + pins each KV head's 20 MiB cache in GB10's 24 MiB L2! Requires max pos < 262144 (blk < 65536).
extern "C" __global__ void __launch_bounds__(512, 1) attn_tc_qsa_union16(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        const int* __restrict__ sel, const int* __restrict__ ncomp, bf16* __restrict__ gated, int r_start, int r_end) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);                      // 16 KiB
    bf16* sV = sK + ATK * 256;                                    // 16 KiB
    uint32_t* u_ent = reinterpret_cast<uint32_t*>(dsm + 32768);   // 32 KiB (8192 * 4B)
    float* sSc = reinterpret_cast<float*>(dsm + 65536);           // 16 KiB (8 pairs * 32 * 16 * 4B) -> total 80 KiB
    __shared__ uint32_t sU;
    const int kh = blockIdx.y, r0 = r_start + (int)blockIdx.x * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pair = warp >> 1, h2 = warp & 1;
    const int nq = min(16, r_end - r0);
    const int rA = r0 + pair * 2, rB = rA + 1;
    const bool vA = rA < r_end, vB = rB < r_end;
    const int posA = vA ? rpos[rA] : -1, posB = vB ? rpos[rB] : -1;
    const int compA = vA ? ncomp[rA] : 0, compB = vB ? ncomp[rB] : 0;
    const uint32_t bitA = 1u << (pair * 2), bitB = 1u << (pair * 2 + 1);
    const int sl0 = rslot[r0];
    const bf16* kc = kcache + (size_t)sl0 * maxpos * 512;
    const bf16* vc = vcache + (size_t)sl0 * maxpos * 512;
    uint32_t* htab = reinterpret_cast<uint32_t*>(dsm);
    for (int i = tid; i < 8192; i += 512) htab[i] = 0xFFFFFFFFu;
    if (tid == 0) sU = 0u;
    __syncthreads();
    const int tot_sel = nq * 512;
    for (int idx = tid; idx < tot_sel; idx += 512) {
        const int qi = idx >> 9, bi = idx & 511;
        const uint32_t blk = (uint32_t)sel[(size_t)(r0 + qi) * 512 + bi];
        const uint32_t tag = blk << 16, bit = 1u << qi;
        uint32_t s = (blk * 2654435761u) & 8191u;
        while (true) {
            const uint32_t cur = htab[s];
            if ((cur & 0xFFFF0000u) == tag) { atomicOr(&htab[s], bit); break; }
            if (cur == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&htab[s], 0xFFFFFFFFu, tag | bit);
                if (old == 0xFFFFFFFFu) break;
                if ((old & 0xFFFF0000u) == tag) { atomicOr(&htab[s], bit); break; }
            }
            s = (s + 1u) & 8191u;
        }
    }
    __syncthreads();
    for (int i = tid; i < 8192; i += 512) {
        const uint32_t e = htab[i];
        if (e != 0xFFFFFFFFu) { u_ent[atomicAdd(&sU, 1u)] = e; }
    }
    __syncthreads();
    const int U = (int)sU;
    uint32_t qa[8][4];
    {
        const uint32_t* qA = vA ? (const uint32_t*)(q + (size_t)rA * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
        const uint32_t* qB = vB ? (const uint32_t*)(q + (size_t)rB * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = vA ? qA[ks * 8 + t4]     : 0u;
            qa[ks][1] = vB ? qB[ks * 8 + t4]     : 0u;
            qa[ks][2] = vA ? qA[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = vB ? qB[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float* mySc = sSc + (pair * 32 + lane) * 16;
    auto load_union = [&](bf16* smem, const bf16* gbase, int b0) {
        const int nb = min(8, U - b0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 512) {
            const int kk = i >> 5, pc = i & 31, bi = kk >> 2;
            const bool v = bi < nb;
            const int key = v ? (int)((u_ent[b0 + bi] >> 16) * 4u + (uint32_t)(kk & 3)) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (U > 0) load_union(sK, kc, 0);
    for (int b0 = 0; b0 < U; b0 += 8) {
        const int nb = min(8, U - b0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_union(sV, vc, b0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        if (h2 == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                mySc[nt * 4 + 0] = sc[nt][0]; mySc[nt * 4 + 1] = sc[nt][1];
                mySc[nt * 4 + 2] = sc[nt][2]; mySc[nt * 4 + 3] = sc[nt][3];
            }
        }
        __syncthreads();
        uint32_t pa[2][4];
        float alA = 1.f, alB = 1.f;
        if (h2 == 0) {
            float sA[4][2], sB[4][2];
            float mcA = -INFINITY, mcB = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int bi = nt * 2 + (t4 >> 1);
                const uint32_t bm = bi < nb ? (u_ent[b0 + bi] & 0xFFFFu) : 0u;
                const bool okA = vA && ((bm & bitA) != 0u);
                const bool okB = vB && ((bm & bitB) != 0u);
                sA[nt][0] = okA ? (sc[nt][0] + mySc[nt * 4 + 0]) * 0.0625f : -INFINITY;
                sA[nt][1] = okA ? (sc[nt][1] + mySc[nt * 4 + 1]) * 0.0625f : -INFINITY;
                sB[nt][0] = okB ? (sc[nt][2] + mySc[nt * 4 + 2]) * 0.0625f : -INFINITY;
                sB[nt][1] = okB ? (sc[nt][3] + mySc[nt * 4 + 3]) * 0.0625f : -INFINITY;
                mcA = fmaxf(mcA, fmaxf(sA[nt][0], sA[nt][1]));
                mcB = fmaxf(mcB, fmaxf(sB[nt][0], sB[nt][1]));
            }
            mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 1)); mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 2));
            mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 1)); mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 2));
            const bool a_has = mcA > -1e30f, b_has = mcB > -1e30f;
            const float mnA = a_has ? fmaxf(mA, mcA) : mA; alA = a_has ? __expf(mA - mnA) : 1.f;
            const float mnB = b_has ? fmaxf(mB, mcB) : mB; alB = b_has ? __expf(mB - mnB) : 1.f;
            float psA = 0.f, psB = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const float pA0 = a_has ? __expf(sA[2 * ks][0]     - mnA) : 0.f, pA1 = a_has ? __expf(sA[2 * ks][1]     - mnA) : 0.f;
                const float pA2 = a_has ? __expf(sA[2 * ks + 1][0] - mnA) : 0.f, pA3 = a_has ? __expf(sA[2 * ks + 1][1] - mnA) : 0.f;
                const float pB0 = b_has ? __expf(sB[2 * ks][0]     - mnB) : 0.f, pB1 = b_has ? __expf(sB[2 * ks][1]     - mnB) : 0.f;
                const float pB2 = b_has ? __expf(sB[2 * ks + 1][0] - mnB) : 0.f, pB3 = b_has ? __expf(sB[2 * ks + 1][1] - mnB) : 0.f;
                pa[ks][0] = pk2(pA0, pA1); pa[ks][1] = pk2(pB0, pB1);
                pa[ks][2] = pk2(pA2, pA3); pa[ks][3] = pk2(pB2, pB3);
                psA += pA0 + pA1 + pA2 + pA3;
                psB += pB0 + pB1 + pB2 + pB3;
            }
            psA += __shfl_xor_sync(0xffffffffu, psA, 1); psA += __shfl_xor_sync(0xffffffffu, psA, 2);
            psB += __shfl_xor_sync(0xffffffffu, psB, 1); psB += __shfl_xor_sync(0xffffffffu, psB, 2);
            if (a_has) { lA = lA * alA + psA; mA = mnA; }
            if (b_has) { lB = lB * alB + psB; mB = mnB; }
            uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
            myPa[0] = pa[0][0]; myPa[1] = pa[0][1]; myPa[2] = pa[0][2]; myPa[3] = pa[0][3];
            myPa[4] = pa[1][0]; myPa[5] = pa[1][1]; myPa[6] = pa[1][2]; myPa[7] = pa[1][3];
            mySc[8] = alA; mySc[9] = alB;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b0 + 8 < U) load_union(sK, kc, b0 + 8);
        if (h2 == 1) {
            const uint32_t* myPa = reinterpret_cast<const uint32_t*>(mySc);
            pa[0][0] = myPa[0]; pa[0][1] = myPa[1]; pa[0][2] = myPa[2]; pa[0][3] = myPa[3];
            pa[1][0] = myPa[4]; pa[1][1] = myPa[5]; pa[1][2] = myPa[6]; pa[1][3] = myPa[7];
            alA = mySc[8]; alB = mySc[9];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    const int min_tail = 4 * ncomp[r0];
    const int max_end = rpos[r0 + nq - 1] + 1;
    const int tail_loA = 4 * compA, tail_loB = 4 * compB;
    auto load_tail = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(ATK, max_end - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 512) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const size_t off = ((size_t)(c0 + kk) * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    __syncthreads();
    if (min_tail < max_end) load_tail(sK, kc, min_tail);
    for (int c0 = min_tail; c0 < max_end; c0 += ATK) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tail(sV, vc, c0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        if (h2 == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                mySc[nt * 4 + 0] = sc[nt][0]; mySc[nt * 4 + 1] = sc[nt][1];
                mySc[nt * 4 + 2] = sc[nt][2]; mySc[nt * 4 + 3] = sc[nt][3];
            }
        }
        __syncthreads();
        uint32_t pa[2][4];
        float alA = 1.f, alB = 1.f;
        if (h2 == 0) {
            float sA[4][2], sB[4][2];
            float mcA = -INFINITY, mcB = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int col = c0 + nt * 8 + 2 * t4;
                sA[nt][0] = (vA && col     >= tail_loA && col     <= posA) ? (sc[nt][0] + mySc[nt * 4 + 0]) * 0.0625f : -INFINITY;
                sA[nt][1] = (vA && col + 1 >= tail_loA && col + 1 <= posA) ? (sc[nt][1] + mySc[nt * 4 + 1]) * 0.0625f : -INFINITY;
                sB[nt][0] = (vB && col     >= tail_loB && col     <= posB) ? (sc[nt][2] + mySc[nt * 4 + 2]) * 0.0625f : -INFINITY;
                sB[nt][1] = (vB && col + 1 >= tail_loB && col + 1 <= posB) ? (sc[nt][3] + mySc[nt * 4 + 3]) * 0.0625f : -INFINITY;
                mcA = fmaxf(mcA, fmaxf(sA[nt][0], sA[nt][1]));
                mcB = fmaxf(mcB, fmaxf(sB[nt][0], sB[nt][1]));
            }
            mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 1)); mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 2));
            mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 1)); mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 2));
            const bool a_has = mcA > -1e30f, b_has = mcB > -1e30f;
            const float mnA = a_has ? fmaxf(mA, mcA) : mA; alA = a_has ? __expf(mA - mnA) : 1.f;
            const float mnB = b_has ? fmaxf(mB, mcB) : mB; alB = b_has ? __expf(mB - mnB) : 1.f;
            float psA = 0.f, psB = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const float pA0 = a_has ? __expf(sA[2 * ks][0]     - mnA) : 0.f, pA1 = a_has ? __expf(sA[2 * ks][1]     - mnA) : 0.f;
                const float pA2 = a_has ? __expf(sA[2 * ks + 1][0] - mnA) : 0.f, pA3 = a_has ? __expf(sA[2 * ks + 1][1] - mnA) : 0.f;
                const float pB0 = b_has ? __expf(sB[2 * ks][0]     - mnB) : 0.f, pB1 = b_has ? __expf(sB[2 * ks][1]     - mnB) : 0.f;
                const float pB2 = b_has ? __expf(sB[2 * ks + 1][0] - mnB) : 0.f, pB3 = b_has ? __expf(sB[2 * ks + 1][1] - mnB) : 0.f;
                pa[ks][0] = pk2(pA0, pA1); pa[ks][1] = pk2(pB0, pB1);
                pa[ks][2] = pk2(pA2, pA3); pa[ks][3] = pk2(pB2, pB3);
                psA += pA0 + pA1 + pA2 + pA3;
                psB += pB0 + pB1 + pB2 + pB3;
            }
            psA += __shfl_xor_sync(0xffffffffu, psA, 1); psA += __shfl_xor_sync(0xffffffffu, psA, 2);
            psB += __shfl_xor_sync(0xffffffffu, psB, 1); psB += __shfl_xor_sync(0xffffffffu, psB, 2);
            if (a_has) { lA = lA * alA + psA; mA = mnA; }
            if (b_has) { lB = lB * alB + psB; mB = mnB; }
            uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
            myPa[0] = pa[0][0]; myPa[1] = pa[0][1]; myPa[2] = pa[0][2]; myPa[3] = pa[0][3];
            myPa[4] = pa[1][0]; myPa[5] = pa[1][1]; myPa[6] = pa[1][2]; myPa[7] = pa[1][3];
            mySc[8] = alA; mySc[9] = alB;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c0 + ATK < max_end) load_tail(sK, kc, c0 + ATK);
        if (h2 == 1) {
            const uint32_t* myPa = reinterpret_cast<const uint32_t*>(mySc);
            pa[0][0] = myPa[0]; pa[0][1] = myPa[1]; pa[0][2] = myPa[2]; pa[0][3] = myPa[3];
            pa[1][0] = myPa[4]; pa[1][1] = myPa[5]; pa[1][2] = myPa[6]; pa[1][3] = myPa[7];
            alA = mySc[8]; alB = mySc[9];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    if (h2 == 0) { mySc[10] = 1.0f / lA; mySc[11] = 1.0f / lB; }
    __syncthreads();
    const float invA = mySc[10], invB = mySc[11];
    const int h = kh * ATTN_QPKV + g;
    if (vA) {
        const bf16* qgr = qg + (size_t)rA * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rA * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][0] * invA) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][1] * invA) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
    if (vB) {
        const bf16* qgr = qg + (size_t)rB * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rB * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][2] * invB) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][3] * invB) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
}


// ---------------- Shared-expert-only SwiGLU (when routed SwiGLU is fused into tc_pmoe4_nv_sw) ----------------
// grid (2, M) x 256 -> only 512 elements per row!
extern "C" __global__ void __launch_bounds__(256) shared_swiglu_b(const float* __restrict__ sg, const float* __restrict__ su, bf16* __restrict__ sact) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    const float g = bfr(sg[(size_t)r * MOE_I + c]), u = bfr(su[(size_t)r * MOE_I + c]);
    sact[(size_t)r * MOE_I + c] = __float2bfloat16_rn(bfr(g / (expf(-g) + 1.0f)) * u);
}

// ---------------- Vectorized uint4 (16B = 8 bf16) hc_wb_rinv_v4_b (256 threads/CTA, 8x fewer mem ops) ----------------
__device__ __forceinline__ void unp8(uint4 v, float* f) {
    f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xffff0000u);
    f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xffff0000u);
    f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xffff0000u);
    f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ uint4 pck8(const float* f) {
    uint4 v;
    v.x = pk2(f[0], f[1]); v.y = pk2(f[2], f[3]); v.z = pk2(f[4], f[5]); v.w = pk2(f[6], f[7]);
    return v;
}
extern "C" __global__ void __launch_bounds__(256, 4) hc_wb_rinv_v4_b(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ slots, const float* __restrict__ wts, int nslots, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, float* __restrict__ rinv_out,
        const bf16* __restrict__ inj_w, float* __restrict__ inj_out) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x, d0 = tid * 8;
    const size_t ro = (size_t)r * SD;
    float b[8];
    if (branch_bf) {
        unp8(*reinterpret_cast<const uint4*>(branch_bf + (size_t)r * D + d0), b);
    } else if (nslots < 0) {
        const float* sp = slots + (size_t)r * D + d0;
        const float4 f0 = *reinterpret_cast<const float4*>(sp), f1 = *reinterpret_cast<const float4*>(sp + 4);
        const float sw = wts[r * MOE_NSLOTS + MOE_TOPK];
        float t[8];
        unp8(*reinterpret_cast<const uint4*>(sd_bf + (size_t)r * D + d0), t);
        b[0] = bfr(f0.x + t[0] * sw); b[1] = bfr(f0.y + t[1] * sw); b[2] = bfr(f0.z + t[2] * sw); b[3] = bfr(f0.w + t[3] * sw);
        b[4] = bfr(f1.x + t[4] * sw); b[5] = bfr(f1.y + t[5] * sw); b[6] = bfr(f1.z + t[6] * sw); b[7] = bfr(f1.w + t[7] * sw);
    } else {
#pragma unroll
        for (int k = 0; k < 8; k++) b[k] = 0.f;
        for (int j = 0; j < nslots; j++) {
            const float w = wts[r * MOE_NSLOTS + j];
            float t[8];
            if (sb && j < MOE_TOPK) {
                uint4 v;
                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sb + ((size_t)r * MOE_TOPK + j) * D + d0));
                unp8(v, t);
            }
            else if (sd_bf && j == MOE_TOPK) unp8(*reinterpret_cast<const uint4*>(sd_bf + (size_t)r * D + d0), t);
            else {
                const float* sp = slots + ((size_t)r * MOE_NSLOTS + j) * D + d0;
                const float4 f0 = *reinterpret_cast<const float4*>(sp), f1 = *reinterpret_cast<const float4*>(sp + 4);
                t[0] = bfr(f0.x); t[1] = bfr(f0.y); t[2] = bfr(f0.z); t[3] = bfr(f0.w);
                t[4] = bfr(f1.x); t[5] = bfr(f1.y); t[6] = bfr(f1.z); t[7] = bfr(f1.w);
            }
#pragma unroll
            for (int k = 0; k < 8; k++) b[k] += t[k] * w;
        }
#pragma unroll
        for (int k = 0; k < 8; k++) b[k] = bfr(b[k]);
    }
    const float injs[4] = {inj[r * 4 + 0], inj[r * 4 + 1], inj[r * 4 + 2], inj[r * 4 + 3]};
    float ia0 = 0.f, ia1 = 0.f, ia2 = 0.f, ia3 = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) {
        const size_t so = (size_t)s * D + d0;
        float hv[8];
        unp8(*reinterpret_cast<const uint4*>(h + ro + so), hv);
        float ssq = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float v = bfr(hv[k] + bfr(b[k] * injs[s]));
            hv[k] = v;
            ssq = fmaf(v, v, ssq);
        }
        *reinterpret_cast<uint4*>(h + ro + so) = pck8(hv);
        const float ss = block_sum(ssq);
        const float rinv = 1.0f / sqrtf(ss / D + 1e-6f);
        if (tid == 0) rinv_out[r * 4 + s] = rinv;
        if (inj_w) {
            float nwv[8], iw0[8], iw1[8], iw2[8], iw3[8];
            unp8(*reinterpret_cast<const uint4*>(nw + so), nwv);
            unp8(*reinterpret_cast<const uint4*>(inj_w + (size_t)0 * SD + so), iw0);
            unp8(*reinterpret_cast<const uint4*>(inj_w + (size_t)1 * SD + so), iw1);
            unp8(*reinterpret_cast<const uint4*>(inj_w + (size_t)2 * SD + so), iw2);
            unp8(*reinterpret_cast<const uint4*>(inj_w + (size_t)3 * SD + so), iw3);
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const float nf = bfr(hv[k] * rinv * (1.0f + nwv[k]));
                ia0 = fmaf(nf, iw0[k], ia0);
                ia1 = fmaf(nf, iw1[k], ia1);
                ia2 = fmaf(nf, iw2[k], ia2);
                ia3 = fmaf(nf, iw3[k], ia3);
            }
        }
    }
    if (inj_w) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ia0 += __shfl_xor_sync(0xffffffffu, ia0, o);
            ia1 += __shfl_xor_sync(0xffffffffu, ia1, o);
            ia2 += __shfl_xor_sync(0xffffffffu, ia2, o);
            ia3 += __shfl_xor_sync(0xffffffffu, ia3, o);
        }
        __shared__ float ism[4][8];
        const int w = tid >> 5, l = tid & 31;
        if (l == 0) { ism[0][w] = ia0; ism[1][w] = ia1; ism[2][w] = ia2; ism[3][w] = ia3; }
        __syncthreads();
        if (tid < 4) {
            float sv = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) sv += ism[tid][j];
            const float v = bfr(bfr(sv) / 4.0f);
            inj_out[r * 4 + tid] = bfr(2.0f * bfr(sigm(v)));
        }
    }
}

// ---------------- Bit-Exact Union-Masked QSA-Flash (Br=4, Bc=32, 0-spill, 44 KiB SMEM -> 2 CTAs/SM!) ----------------
// 4 warps = 2 query-pairs x 2 D/K halves: tighter 4-query union (~2x smaller U than union8) + 2x SM occupancy!
extern "C" __global__ void __launch_bounds__(128, 2) attn_tc_qsa_union4(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const bf16* __restrict__ qg, const int* __restrict__ rpos, const int* __restrict__ rslot, int maxpos,
        const int* __restrict__ sel, const int* __restrict__ ncomp, bf16* __restrict__ gated, int r_start, int r_end) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t dsm[];
    bf16* sK = reinterpret_cast<bf16*>(dsm);                     // 16 KiB
    bf16* sV = sK + ATK * 256;                                   // 16 KiB
    uint32_t* u_ent = reinterpret_cast<uint32_t*>(dsm + 32768);  // 8 KiB (2048 * 4B)
    float* sSc = reinterpret_cast<float*>(dsm + 40960);          // 4 KiB (2 pairs * 32 * 16 * 4B) -> total 44 KiB!
    __shared__ uint32_t sU;
    const int kh = blockIdx.x, r0 = r_start + (int)blockIdx.y * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int pair = warp >> 1, h2 = warp & 1;
    const int nq = min(4, r_end - r0);
    const int rA = r0 + pair * 2, rB = rA + 1;
    const bool vA = rA < r_end, vB = rB < r_end;
    const int posA = vA ? rpos[rA] : -1, posB = vB ? rpos[rB] : -1;
    const int compA = vA ? ncomp[rA] : 0, compB = vB ? ncomp[rB] : 0;
    const uint32_t bitA = 1u << (pair * 2), bitB = 1u << (pair * 2 + 1);
    const int sl0 = rslot[r0];
    const bf16* kc = kcache + (size_t)sl0 * maxpos * 512;
    const bf16* vc = vcache + (size_t)sl0 * maxpos * 512;
    uint32_t* htab = reinterpret_cast<uint32_t*>(dsm);           // 4096 * 4B = 16 KiB inside sK!
    for (int i = tid; i < 4096; i += 128) htab[i] = 0xFFFFFFFFu;
    if (tid == 0) sU = 0u;
    __syncthreads();
    const int tot_sel = nq * 512;
    for (int idx = tid; idx < tot_sel; idx += 128) {
        const int qi = idx >> 9, bi = idx & 511;
        const uint32_t blk = (uint32_t)sel[(size_t)(r0 + qi) * 512 + bi];
        const uint32_t tag = blk << 4, bit = 1u << qi;
        uint32_t s = (blk * 2654435761u) & 4095u;
        while (true) {
            const uint32_t cur = htab[s];
            if ((cur & 0xFFFFFFF0u) == tag) { atomicOr(&htab[s], bit); break; }
            if (cur == 0xFFFFFFFFu) {
                const uint32_t old = atomicCAS(&htab[s], 0xFFFFFFFFu, tag | bit);
                if (old == 0xFFFFFFFFu) break;
                if ((old & 0xFFFFFFF0u) == tag) { atomicOr(&htab[s], bit); break; }
            }
            s = (s + 1u) & 4095u;
        }
    }
    __syncthreads();
    for (int i = tid; i < 4096; i += 128) {
        const uint32_t e = htab[i];
        if (e != 0xFFFFFFFFu) { u_ent[atomicAdd(&sU, 1u)] = e; }
    }
    __syncthreads();
    const int U = (int)sU;
    uint32_t qa[8][4];
    {
        const uint32_t* qA = vA ? (const uint32_t*)(q + (size_t)rA * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
        const uint32_t* qB = vB ? (const uint32_t*)(q + (size_t)rB * ATTN_QOUT + (size_t)(kh * ATTN_QPKV + g) * 256 + h2 * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = vA ? qA[ks * 8 + t4]     : 0u;
            qa[ks][1] = vB ? qB[ks * 8 + t4]     : 0u;
            qa[ks][2] = vA ? qA[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = vB ? qB[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
    float mA = -INFINITY, lA = 0.f, mB = -INFINITY, lB = 0.f;
    float* mySc = sSc + (pair * 32 + lane) * 16;
    auto load_union = [&](bf16* smem, const bf16* gbase, int b0) {
        const int nb = min(8, U - b0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31, bi = kk >> 2;
            const bool v = bi < nb;
            const int key = v ? (int)((u_ent[b0 + bi] >> 4) * 4u + (uint32_t)(kk & 3)) : 0;
            const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
            cp16_a(smem + (kk * 32 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (U > 0) load_union(sK, kc, 0);
    for (int b0 = 0; b0 < U; b0 += 8) {
        const int nb = min(8, U - b0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_union(sV, vc, b0);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        if (h2 == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                mySc[nt * 4 + 0] = sc[nt][0]; mySc[nt * 4 + 1] = sc[nt][1];
                mySc[nt * 4 + 2] = sc[nt][2]; mySc[nt * 4 + 3] = sc[nt][3];
            }
        }
        __syncthreads();
        uint32_t pa[2][4];
        float alA = 1.f, alB = 1.f;
        if (h2 == 0) {
            float sA[4][2], sB[4][2];
            float mcA = -INFINITY, mcB = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int bi = nt * 2 + (t4 >> 1);
                const uint32_t bm = bi < nb ? (u_ent[b0 + bi] & 0xFu) : 0u;
                const bool okA = vA && ((bm & bitA) != 0u);
                const bool okB = vB && ((bm & bitB) != 0u);
                sA[nt][0] = okA ? (sc[nt][0] + mySc[nt * 4 + 0]) * 0.0625f : -INFINITY;
                sA[nt][1] = okA ? (sc[nt][1] + mySc[nt * 4 + 1]) * 0.0625f : -INFINITY;
                sB[nt][0] = okB ? (sc[nt][2] + mySc[nt * 4 + 2]) * 0.0625f : -INFINITY;
                sB[nt][1] = okB ? (sc[nt][3] + mySc[nt * 4 + 3]) * 0.0625f : -INFINITY;
                mcA = fmaxf(mcA, fmaxf(sA[nt][0], sA[nt][1]));
                mcB = fmaxf(mcB, fmaxf(sB[nt][0], sB[nt][1]));
            }
            mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 1)); mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 2));
            mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 1)); mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 2));
            const bool a_has = mcA > -1e30f, b_has = mcB > -1e30f;
            const float mnA = a_has ? fmaxf(mA, mcA) : mA; alA = a_has ? __expf(mA - mnA) : 1.f;
            const float mnB = b_has ? fmaxf(mB, mcB) : mB; alB = b_has ? __expf(mB - mnB) : 1.f;
            float psA = 0.f, psB = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const float pA0 = a_has ? __expf(sA[2 * ks][0]     - mnA) : 0.f, pA1 = a_has ? __expf(sA[2 * ks][1]     - mnA) : 0.f;
                const float pA2 = a_has ? __expf(sA[2 * ks + 1][0] - mnA) : 0.f, pA3 = a_has ? __expf(sA[2 * ks + 1][1] - mnA) : 0.f;
                const float pB0 = b_has ? __expf(sB[2 * ks][0]     - mnB) : 0.f, pB1 = b_has ? __expf(sB[2 * ks][1]     - mnB) : 0.f;
                const float pB2 = b_has ? __expf(sB[2 * ks + 1][0] - mnB) : 0.f, pB3 = b_has ? __expf(sB[2 * ks + 1][1] - mnB) : 0.f;
                pa[ks][0] = pk2(pA0, pA1); pa[ks][1] = pk2(pB0, pB1);
                pa[ks][2] = pk2(pA2, pA3); pa[ks][3] = pk2(pB2, pB3);
                psA += pA0 + pA1 + pA2 + pA3;
                psB += pB0 + pB1 + pB2 + pB3;
            }
            psA += __shfl_xor_sync(0xffffffffu, psA, 1); psA += __shfl_xor_sync(0xffffffffu, psA, 2);
            psB += __shfl_xor_sync(0xffffffffu, psB, 1); psB += __shfl_xor_sync(0xffffffffu, psB, 2);
            if (a_has) { lA = lA * alA + psA; mA = mnA; }
            if (b_has) { lB = lB * alB + psB; mB = mnB; }
            uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
            myPa[0] = pa[0][0]; myPa[1] = pa[0][1]; myPa[2] = pa[0][2]; myPa[3] = pa[0][3];
            myPa[4] = pa[1][0]; myPa[5] = pa[1][1]; myPa[6] = pa[1][2]; myPa[7] = pa[1][3];
            mySc[8] = alA; mySc[9] = alB;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b0 + 8 < U) load_union(sK, kc, b0 + 8);
        if (h2 == 1) {
            const uint32_t* myPa = reinterpret_cast<const uint32_t*>(mySc);
            pa[0][0] = myPa[0]; pa[0][1] = myPa[1]; pa[0][2] = myPa[2]; pa[0][3] = myPa[3];
            pa[1][0] = myPa[4]; pa[1][1] = myPa[5]; pa[1][2] = myPa[6]; pa[1][3] = myPa[7];
            alA = mySc[8]; alB = mySc[9];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
    }
    const int min_tail = 4 * ncomp[r0];
    const int max_end = rpos[r0 + nq - 1] + 1;
    const int tail_loA = 4 * compA, tail_loB = 4 * compB;
    __syncthreads();
    for (int c0 = min_tail; c0 < max_end; c0 += ATK) {
        const int cn = min(ATK, max_end - c0);
#pragma unroll
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            const bool v = kk < cn;
            const size_t off = ((size_t)(c0 + kk) * 2 + kh) * 256 + pc * 8;
            cp16_a(sK + (kk * 32 + (pc ^ (kk & 7))) * 8, kc + (v ? off : 0), v);
            cp16_a(sV + (kk * 32 + (pc ^ (kk & 7))) * 8, vc + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) { sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f; }
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int pc = (h2 * 8 + ks) * 2 + khalf;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int krow = nt * 8 + (lane & 7);
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 32 + (pc ^ (krow & 7))) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(sc[nt][0]), "+f"(sc[nt][1]), "+f"(sc[nt][2]), "+f"(sc[nt][3])
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
        }
        if (h2 == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                mySc[nt * 4 + 0] = sc[nt][0]; mySc[nt * 4 + 1] = sc[nt][1];
                mySc[nt * 4 + 2] = sc[nt][2]; mySc[nt * 4 + 3] = sc[nt][3];
            }
        }
        __syncthreads();
        uint32_t pa[2][4];
        float alA = 1.f, alB = 1.f;
        if (h2 == 0) {
            float sA[4][2], sB[4][2];
            float mcA = -INFINITY, mcB = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int col = c0 + nt * 8 + 2 * t4;
                sA[nt][0] = (vA && col     >= tail_loA && col     <= posA) ? (sc[nt][0] + mySc[nt * 4 + 0]) * 0.0625f : -INFINITY;
                sA[nt][1] = (vA && col + 1 >= tail_loA && col + 1 <= posA) ? (sc[nt][1] + mySc[nt * 4 + 1]) * 0.0625f : -INFINITY;
                sB[nt][0] = (vB && col     >= tail_loB && col     <= posB) ? (sc[nt][2] + mySc[nt * 4 + 2]) * 0.0625f : -INFINITY;
                sB[nt][1] = (vB && col + 1 >= tail_loB && col + 1 <= posB) ? (sc[nt][3] + mySc[nt * 4 + 3]) * 0.0625f : -INFINITY;
                mcA = fmaxf(mcA, fmaxf(sA[nt][0], sA[nt][1]));
                mcB = fmaxf(mcB, fmaxf(sB[nt][0], sB[nt][1]));
            }
            mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 1)); mcA = fmaxf(mcA, __shfl_xor_sync(0xffffffffu, mcA, 2));
            mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 1)); mcB = fmaxf(mcB, __shfl_xor_sync(0xffffffffu, mcB, 2));
            const bool a_has = mcA > -1e30f, b_has = mcB > -1e30f;
            const float mnA = a_has ? fmaxf(mA, mcA) : mA; alA = a_has ? __expf(mA - mnA) : 1.f;
            const float mnB = b_has ? fmaxf(mB, mcB) : mB; alB = b_has ? __expf(mB - mnB) : 1.f;
            float psA = 0.f, psB = 0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const float pA0 = a_has ? __expf(sA[2 * ks][0]     - mnA) : 0.f, pA1 = a_has ? __expf(sA[2 * ks][1]     - mnA) : 0.f;
                const float pA2 = a_has ? __expf(sA[2 * ks + 1][0] - mnA) : 0.f, pA3 = a_has ? __expf(sA[2 * ks + 1][1] - mnA) : 0.f;
                const float pB0 = b_has ? __expf(sB[2 * ks][0]     - mnB) : 0.f, pB1 = b_has ? __expf(sB[2 * ks][1]     - mnB) : 0.f;
                const float pB2 = b_has ? __expf(sB[2 * ks + 1][0] - mnB) : 0.f, pB3 = b_has ? __expf(sB[2 * ks + 1][1] - mnB) : 0.f;
                pa[ks][0] = pk2(pA0, pA1); pa[ks][1] = pk2(pB0, pB1);
                pa[ks][2] = pk2(pA2, pA3); pa[ks][3] = pk2(pB2, pB3);
                psA += pA0 + pA1 + pA2 + pA3;
                psB += pB0 + pB1 + pB2 + pB3;
            }
            psA += __shfl_xor_sync(0xffffffffu, psA, 1); psA += __shfl_xor_sync(0xffffffffu, psA, 2);
            psB += __shfl_xor_sync(0xffffffffu, psB, 1); psB += __shfl_xor_sync(0xffffffffu, psB, 2);
            if (a_has) { lA = lA * alA + psA; mA = mnA; }
            if (b_has) { lB = lB * alB + psB; mB = mnB; }
            uint32_t* myPa = reinterpret_cast<uint32_t*>(mySc);
            myPa[0] = pa[0][0]; myPa[1] = pa[0][1]; myPa[2] = pa[0][2]; myPa[3] = pa[0][3];
            myPa[4] = pa[1][0]; myPa[5] = pa[1][1]; myPa[6] = pa[1][2]; myPa[7] = pa[1][3];
            mySc[8] = alA; mySc[9] = alB;
        }
        __syncthreads();
        if (h2 == 1) {
            const uint32_t* myPa = reinterpret_cast<const uint32_t*>(mySc);
            pa[0][0] = myPa[0]; pa[0][1] = myPa[1]; pa[0][2] = myPa[2]; pa[0][3] = myPa[3];
            pa[1][0] = myPa[4]; pa[1][1] = myPa[5]; pa[1][2] = myPa[6]; pa[1][3] = myPa[7];
            alA = mySc[8]; alB = mySc[9];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            o[i][0] *= alA; o[i][1] *= alA;
            o[i][2] *= alB; o[i][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vrow = ks * 16 + (lane & 15), vswz = vrow & 7;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int pc = h2 * 16 + nt;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 32 + (pc ^ vswz)) * 8);
                uint32_t b0_, b1_;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0_), "=r"(b1_) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                             : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0_), "r"(b1_));
            }
        }
        __syncthreads();
    }
    if (h2 == 0) { mySc[10] = 1.0f / lA; mySc[11] = 1.0f / lB; }
    __syncthreads();
    const float invA = mySc[10], invB = mySc[11];
    const int h = kh * ATTN_QPKV + g;
    if (vA) {
        const bf16* qgr = qg + (size_t)rA * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rA * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][0] * invA) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][1] * invA) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
    if (vB) {
        const bf16* qgr = qg + (size_t)rB * ATTN_QG + (size_t)h * 512 + 256 + h2 * 128;
        bf16* gtr = gated + (size_t)rB * ATTN_QOUT + (size_t)h * 256 + h2 * 128;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const int d = nt * 8 + 2 * t4;
            gtr[d]     = __float2bfloat16_rn(bfr(o[nt][2] * invB) / (1.0f + __expf(-ld(qgr + d))));
            gtr[d + 1] = __float2bfloat16_rn(bfr(o[nt][3] * invB) / (1.0f + __expf(-ld(qgr + d + 1))));
        }
    }
}

// ---------------- Per-row in-place MXFP8 candidate re-scoring for head2 (2026-12-12) ----------------
// Replaces gather(w) + gather(sc) + dense_ks1(nl x nl*K) with 1 direct coalesced launch:
// grid (K / 4, nl) x 128 (1 warp = 32 threads per candidate; 128B coalesced weight loads per step).
// Output y [nl, K] f32. Zero gather buffer copies, 8x fewer dot products at nl=8!
extern "C" __global__ void __launch_bounds__(128, 4) h2_rescore_mx8_b(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const bf16* __restrict__ X,
        const int* __restrict__ cids, float* __restrict__ y, int K) { PDL_ENTRY
    const int r = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ci = (int)blockIdx.x * 4 + warp;
    if (ci >= K) return;
    const int cid = cids[r * K + ci];
    if (cid < 0) { if (lane == 0) y[r * K + ci] = -INFINITY; return; }
    const uint8_t* wr = W + (size_t)cid * D;
    const uint8_t* sr = Ws + (size_t)cid * (D / 32);
    const bf16* xr = X + (size_t)r * D;
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < 16; it++) {
        const int k0 = it * 128 + lane * 4;
        const int grp = k0 >> 5;
        const float sc = __uint_as_float((uint32_t)sr[grp] << 23);
        const uint32_t c4 = *reinterpret_cast<const uint32_t*>(wr + k0);
        const uint2 x4 = *reinterpret_cast<const uint2*>(xr + k0);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(c4 & 0xffffu), __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(c4 >> 16), __NV_E4M3);
        const float2 w0 = __half22float2(*reinterpret_cast<__half2*>(&h0));
        const float2 w1 = __half22float2(*reinterpret_cast<__half2*>(&h1));
        const float x0 = __uint_as_float(x4.x << 16), x1 = __uint_as_float(x4.x & 0xffff0000u);
        const float x2 = __uint_as_float(x4.y << 16), x3 = __uint_as_float(x4.y & 0xffff0000u);
        acc = fmaf(bfr(w0.x * sc), x0, acc);
        acc = fmaf(bfr(w0.y * sc), x1, acc);
        acc = fmaf(bfr(w1.x * sc), x2, acc);
        acc = fmaf(bfr(w1.y * sc), x3, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r * K + ci] = acc;
}

// ============================================================================================================
// DDTree + TreeWY: 100% Bit-Exact Speculative Tree Verification & Commit Kernels (2026-12-12, B <= 16, nseg=1)
// ============================================================================================================

// PLE Layer-1 tree apply: exact 10-tap dilated conv1d (taps at -9, -6, -3, 0) walking par[r] instead of r-1!
// grid (4, 1) x 1024, dynamic SMEM = 9 * D * 2 = 36 KiB.
extern "C" __global__ void __launch_bounds__(1024) ple_apply_tree_b(bf16* __restrict__ h, const float* __restrict__ keys, const float* __restrict__ vals,
        const bf16* __restrict__ norm_key, const bf16* __restrict__ norm_query, const bf16* __restrict__ norm_conv, const bf16* __restrict__ cw,
        const bf16* __restrict__ tails, const int* __restrict__ hdr, const int* __restrict__ par, int m, bf16* __restrict__ nrb) { PDL_ENTRY
    const int s = blockIdx.x, slot = hdr[0];
    const bf16* tailg = tails + (size_t)slot * 9 * SD;
    extern __shared__ bf16 tl[];
    for (int d = threadIdx.x; d < D; d += blockDim.x) for (int t = 0; t < 9; t++) tl[t * D + d] = tailg[t * SD + s * D + d];
    __syncthreads();
    for (int r = 0; r < m; r++) {
        // Find ancestor at 3, 6, 9 steps back along par[]
        int a3 = r, d3 = 0; while (d3 < 3 && a3 >= 0) { a3 = par[a3]; d3++; }
        int a6 = a3, d6 = d3; while (d6 < 6 && a6 >= 0) { a6 = par[a6]; d6++; }
        int a9 = a6, d9 = d6; while (d9 < 9 && a9 >= 0) { a9 = par[a9]; d9++; }
        const int t3 = 9 - (3 - d3) - (a3 < 0 ? 1 : 0); // Wait: exact step back! Let's compute directly:
        // If step_back = S: start p = par[r], walked = 1; while (walked < S && p >= 0) { p = par[p]; walked++; }
        // If p >= 0: value is nrb[p]; else fell off root after `depth(r)` steps, so need `S - depth(r)` steps into tail -> tail index = 9 - (S - depth(r))!
        int dep = 0, tmp = r; while (par[tmp] >= 0) { tmp = par[tmp]; dep++; }
        auto anc_at = [&](int step) -> int {
            if (step > dep) return -(step - dep); // negative: -(offset into pre-root tail, 1 = tl[8], 9 = tl[0])
            int p = r;
            for (int k = 0; k < step; k++) p = par[p];
            return p;
        };
        const int p3 = anc_at(3), p6 = anc_at(6), p9 = anc_at(9);
        (void)t3; (void)a3; (void)a6; (void)a9; (void)d3; (void)d6; (void)d9;
        bf16* hr = h + (size_t)r * SD;
        const float* kr = keys + (size_t)r * SD;
        const float* vr = vals + (size_t)r * D;
        float kss = 0.f, qss = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) { float k = bfr(kr[s * D + d]), q = ld(hr + s * D + d); kss += k * k; qss += q * q; }
        kss = block_sum(kss); qss = block_sum(qss);
        const float krinv = 1.0f / sqrtf(kss / D + 1e-6f), qrinv = 1.0f / sqrtf(qss / D + 1e-6f);
        float dot = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const int e = s * D + d;
            const float kn = bfr(bfr(kr[e]) * krinv * (1.0f + ld(norm_key + e)));
            const float qn = bfr(ld(hr + e) * qrinv * (1.0f + ld(norm_query + e)));
            dot += bfr(kn * qn);
        }
        dot = block_sum(dot);
        float gate = bfr(dot / sqrtf((float)D));
        gate = gate == 0.f ? 0.f : bfr(copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate));
        const float sg = bfr(sigm(gate));
        float gss = 0.f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) { float gv = bfr(sg * bfr(vr[d])); gss += gv * gv; }
        gss = block_sum(gss);
        const float grinv = 1.0f / sqrtf(gss / D + 1e-6f);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const int e = s * D + d;
            const float gv = bfr(sg * bfr(vr[d]));
            const float nr = bfr(gv * grinv * (1.0f + ld(norm_conv + e)));
            const float v9 = p9 >= 0 ? ld(nrb + (size_t)p9 * SD + e) : ld(tl + (9 + p9) * D + d);
            const float v6 = p6 >= 0 ? ld(nrb + (size_t)p6 * SD + e) : ld(tl + (9 + p6) * D + d);
            const float v3 = p3 >= 0 ? ld(nrb + (size_t)p3 * SD + e) : ld(tl + (9 + p3) * D + d);
            float acc = ld(cw + e * 4 + 0) * v9;
            acc += ld(cw + e * 4 + 1) * v6;
            acc += ld(cw + e * 4 + 2) * v3;
            acc += ld(cw + e * 4 + 3) * nr;
            const float a = bfr(acc);
            const float ple = bfr(gv + bfr(a / (1.0f + expf(-a))));
            hr[e] = __float2bfloat16_rn(ld(hr + e) + ple);
            nrb[(size_t)r * SD + e] = __float2bfloat16_rn(nr);
        }
        __syncthreads();
    }
}

// Commit winning tree path path[0..n-1] into PLE tail. grid (SD/256) x 256.
extern "C" __global__ void ple_commit_tree_b(bf16* __restrict__ tails, const bf16* __restrict__ nrb, int slot, const int* __restrict__ path, int n) { PDL_ENTRY
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= SD || n <= 0) return;
    bf16* tail = tails + (size_t)slot * 9 * SD;
    bf16 v[9];
    for (int t = 0; t < 9; t++) v[t] = tail[t * SD + e];
    for (int i = 0; i < n; i++) {
        for (int t = 0; t < 8; t++) v[t] = v[t + 1];
        v[8] = nrb[(size_t)path[i] * SD + e];
    }
    for (int t = 0; t < 9; t++) tail[t * SD + e] = v[t];
}

// GDN 4-tap conv1d over arbitrary tree topology par[0..m-1]. grid (SD/256) x 256.
extern "C" __global__ void gdn_conv_tree_b(const bf16* __restrict__ P, const bf16* __restrict__ cstate, const bf16* __restrict__ cw,
        bf16* __restrict__ act, bf16* __restrict__ curb, const int* __restrict__ hdr, const int* __restrict__ par, int m) { PDL_ENTRY
    const int c = blockIdx.x * blockDim.x + threadIdx.x, slot = hdr[0];
    if (c >= SD) return;
    const bf16* st = cstate + (size_t)slot * 3 * SD;
    const float s0 = ld(st + c), s1 = ld(st + SD + c), s2 = ld(st + 2 * SD + c);
    const float w0 = ld(cw + c * 4 + 0), w1 = ld(cw + c * 4 + 1), w2 = ld(cw + c * 4 + 2), w3 = ld(cw + c * 4 + 3);
    for (int r = 0; r < m; r++) {
        const int p1 = par[r];
        const int p2 = p1 >= 0 ? par[p1] : -1;
        const int p3 = p2 >= 0 ? par[p2] : -1;
        const float x2 = p1 >= 0 ? ld(P + (size_t)p1 * SD + c) : s2;
        const float x1 = p2 >= 0 ? ld(P + (size_t)p2 * SD + c) : (p1 >= 0 ? s2 : s1);
        const float x0 = p3 >= 0 ? ld(P + (size_t)p3 * SD + c) : (p2 >= 0 ? s2 : (p1 >= 0 ? s1 : s0));
        const float cur = ld(P + (size_t)r * SD + c);
        float acc = w0 * x0; acc += w1 * x1; acc += w2 * x2; acc += w3 * cur;
        act[(size_t)r * SD + c] = __float2bfloat16_rn(acc / (1.0f + expf(-acc)));
        if (curb) curb[(size_t)r * SD + c] = P[(size_t)r * SD + c];
    }
}

// TRUE TreeWY Gated DeltaNet Verification (0-spill 4-warp coalesced, ZERO state snapshots, B <= 16!).
// Reads S_root ONCE into St[32] (never mutated!), computes exact delta[u] & y[u] for every tree node u
// using exact ancestor decay + k_a.k_u / k_a.q_u Gram products. grid (32, 4) x 128.
template <typename ST>
static __device__ __forceinline__ void gdn_treewy_impl(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const ST* __restrict__ state, const int* __restrict__ hdr,
        const int* __restrict__ par, int m, float* __restrict__ dbuf, bf16* __restrict__ ybuf) {
    const int hv = blockIdx.x, hk = hv / GDN_VPK, qtr = blockIdx.y, slot = hdr[0];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = qtr * 32 + lane, k0 = warp * 32;
    __shared__ __align__(16) float s_k[16][128];
    __shared__ __align__(16) float s_q[128];
    __shared__ float s_delta[16][32];
    __shared__ float s_red_k[4][32], s_red_q[4][32];
    __shared__ float s_g[16];
    __shared__ int s_par[16];
    __shared__ float s_kk[16], s_kq[16], s_kq_self;
    const ST* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[32];
#pragma unroll
    for (int i = 0; i < 32; i++) St[i] = st_ld(Sg + (k0 + i) * 128);
    if (tid < m) { s_par[tid] = par[tid]; s_g[tid] = gbuf[tid * GDN_NV + hv]; }
    __syncthreads();
    for (int u = 0; u < m; u++) {
        s_k[u][tid] = kbuf[(size_t)u * 2048 + hk * 128 + tid];
        s_q[tid]    = qbuf[(size_t)u * 2048 + hk * 128 + tid];
        const float beta = bbuf[u * GDN_NV + hv];
        const float vj = (warp == 0) ? ld(act + (size_t)u * SD + 4096 + hv * 128 + j) : 0.f;
        __syncthreads();
        float bk = 0.f, bq = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(s_k[u] + k0 + 4 * i4);
            const float4 q4 = lds4v(s_q + k0 + 4 * i4);
            bk = fmaf(St[4 * i4],     k4.x, bk); bq = fmaf(St[4 * i4],     q4.x, bq);
            bk = fmaf(St[4 * i4 + 1], k4.y, bk); bq = fmaf(St[4 * i4 + 1], q4.y, bq);
            bk = fmaf(St[4 * i4 + 2], k4.z, bk); bq = fmaf(St[4 * i4 + 2], q4.z, bq);
            bk = fmaf(St[4 * i4 + 3], k4.w, bk); bq = fmaf(St[4 * i4 + 3], q4.w, bq);
        }
        s_red_k[warp][lane] = bk;
        s_red_q[warp][lane] = bq;
        int anc[16], na = 0;
        for (int p = s_par[u]; p >= 0 && na < 16; p = s_par[p]) anc[na++] = p;
        if (warp == 1) {
            for (int ai = 0; ai < na; ai++) {
                const int a = anc[ai];
                float d = 0.f;
#pragma unroll
                for (int i = lane; i < 128; i += 32) d = fmaf(s_k[a][i], s_k[u][i], d);
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (lane == 0) s_kk[ai] = d;
            }
        } else if (warp == 2) {
            for (int ai = 0; ai < na; ai++) {
                const int a = anc[ai];
                float d = 0.f;
#pragma unroll
                for (int i = lane; i < 128; i += 32) d = fmaf(s_k[a][i], s_q[i], d);
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (lane == 0) s_kq[ai] = d;
            }
        } else if (warp == 3) {
            float d = 0.f;
#pragma unroll
            for (int i = lane; i < 128; i += 32) d = fmaf(s_k[u][i], s_q[i], d);
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) s_kq_self = d;
        }
        __syncthreads();
        if (warp == 0) {
            const float tot_bk = s_red_k[0][lane] + s_red_k[1][lane] + s_red_k[2][lane] + s_red_k[3][lane];
            const float tot_bq = s_red_q[0][lane] + s_red_q[1][lane] + s_red_q[2][lane] + s_red_q[3][lane];
            float decay = s_g[u], corr_k = 0.f, corr_q = 0.f;
            for (int ai = 0; ai < na; ai++) {
                const int a = anc[ai];
                const float da = s_delta[a][lane];
                corr_k = fmaf(decay * s_kk[ai], da, corr_k);
                corr_q = fmaf(decay * s_kq[ai], da, corr_q);
                decay *= s_g[a];
            }
            const float kvs = fmaf(decay, tot_bk, corr_k);
            const float delta = (vj - kvs) * beta;
            s_delta[u][lane] = delta;
            if (dbuf) dbuf[(size_t)u * GDN_VDIM + hv * 128 + j] = delta;
            const float y = fmaf(decay, tot_bq, fmaf(s_kq_self, delta, corr_q));
            ybuf[(size_t)u * GDN_VDIM + hv * 128 + j] = __float2bfloat16_rn(y);
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_treewy_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const float* __restrict__ state, const int* __restrict__ hdr,
        const int* __restrict__ par, int m, float* __restrict__ dbuf, bf16* __restrict__ ybuf) { PDL_ENTRY
    gdn_treewy_impl<float>(act, qbuf, kbuf, gbuf, bbuf, state, hdr, par, m, dbuf, ybuf);
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_treewy_h16_b(const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, const __half* __restrict__ state, const int* __restrict__ hdr,
        const int* __restrict__ par, int m, float* __restrict__ dbuf, bf16* __restrict__ ybuf) { PDL_ENTRY
    gdn_treewy_impl<__half>(act, qbuf, kbuf, gbuf, bbuf, state, hdr, par, m, dbuf, ybuf);
}

// Fused all-layer GDN state commit along winning tree path path[0..n-1] (0-spill 4-warp register-buffered!).
// grid (32, 4 * n_gdn) x 128: reads & writes Sg ONCE instead of n times (10x faster commit: 1.5ms -> 0.15ms!).
template <typename ST>
static __device__ __forceinline__ void gdn_commit_tree_all_impl(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, int slot, const int* __restrict__ path, int n) {
    if (n <= 0) return;
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int gi = blockIdx.y % n_gdn, qtr = blockIdx.y / n_gdn;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = qtr * 32 + lane, k0 = warp * 32;
    const GdnCommitEnt ent = ents[gi];
    const size_t li = (size_t)ent.li, mmx = (size_t)mmax;
    const float* gbuf = gbuf_all + li * mmx * GDN_NV;
    const float* dbuf = dbuf_all + li * mmx * GDN_VDIM;
    const float* kbuf = kbuf_all + li * mmx * 2048;
    __shared__ __align__(16) float ks[128];
    __shared__ float gs;
    ST* Sg = reinterpret_cast<ST*>(ent.state) + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j;
    float St[32];
#pragma unroll
    for (int i = 0; i < 32; i++) St[i] = st_ld(Sg + (k0 + i) * 128);
    for (int pi = 0; pi < n; pi++) {
        const int r = path[pi];
        ks[tid] = kbuf[(size_t)r * 2048 + hk * 128 + tid];
        if (tid == 0) gs = gbuf[r * GDN_NV + hv];
        const float dj = dbuf[(size_t)r * GDN_VDIM + hv * 128 + j];
        __syncthreads();
        const float g = gs;
#pragma unroll
        for (int i4 = 0; i4 < 8; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St[4 * i4 + 0] = fmaf(k4.x, dj, St[4 * i4 + 0] * g);
            St[4 * i4 + 1] = fmaf(k4.y, dj, St[4 * i4 + 1] * g);
            St[4 * i4 + 2] = fmaf(k4.z, dj, St[4 * i4 + 2] * g);
            St[4 * i4 + 3] = fmaf(k4.w, dj, St[4 * i4 + 3] * g);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 32; i++) st_st(Sg + (k0 + i) * 128, St[i]);
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_tree_all_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, int slot, const int* __restrict__ path, int n) { PDL_ENTRY
    gdn_commit_tree_all_impl<float>(ents, n_gdn, gbuf_all, dbuf_all, kbuf_all, mmax, slot, path, n);
}
extern "C" __global__ void __launch_bounds__(128, 4) gdn_commit_tree_all_h16_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const float* __restrict__ gbuf_all, const float* __restrict__ dbuf_all, const float* __restrict__ kbuf_all,
        int mmax, int slot, const int* __restrict__ path, int n) { PDL_ENTRY
    gdn_commit_tree_all_impl<__half>(ents, n_gdn, gbuf_all, dbuf_all, kbuf_all, mmax, slot, path, n);
}

// Fused all-layer GDN conv commit along winning tree path path[0..n-1]. grid (SD/256, n_gdn) x 256.
extern "C" __global__ void gdn_conv_commit_tree_all_b(const GdnCommitEnt* __restrict__ ents, int n_gdn,
        const bf16* __restrict__ curb_all, int mmax, int slot, const int* __restrict__ path, int n) { PDL_ENTRY
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= SD || n <= 0) return;
    const GdnCommitEnt ent = ents[blockIdx.y];
    const bf16* curb = curb_all + (size_t)ent.li * (size_t)mmax * SD;
    bf16* st = ent.conv + (size_t)slot * 3 * SD;
    bf16 x[3] = {st[c], st[SD + c], st[2 * SD + c]};
    const int s0 = n > 3 ? n - 3 : 0;
    for (int i = s0; i < n; i++) { x[0] = x[1]; x[1] = x[2]; x[2] = curb[(size_t)path[i] * SD + c]; }
    st[c] = x[0]; st[SD + c] = x[1]; st[2 * SD + c] = x[2];
}

// Tree-aware attn_prep: RoPE uses rpos[r] (= pos0 + depth[r]), while K/V cache writes to slot pos (pos0 + r)!
extern "C" __global__ void __launch_bounds__(256) attn_prep_tree_b(const bf16* __restrict__ qg, const float* __restrict__ kf, const float* __restrict__ vf,
        const bf16* __restrict__ qn, const bf16* __restrict__ kn, const float* __restrict__ inv_freq, const int* __restrict__ rpos,
        const int* __restrict__ hdr, int maxpos, bf16* __restrict__ qout, bf16* __restrict__ kcache, bf16* __restrict__ vcache) { PDL_ENTRY
    const int hb = blockIdx.x, d = threadIdx.x, r = blockIdx.y, pos = rpos[r], slot = hdr[0], pos0 = hdr[1];
    const bool isq = hb < ATTN_NQ;
    const float x = isq ? ld(qg + (size_t)r * ATTN_QG + hb * 512 + d) : bfr(kf[r * 512 + (hb - ATTN_NQ) * 256 + d]);
    const float ss = block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 256.0f + 1e-6f);
    __shared__ float xn[256];
    xn[d] = bfr(x * rinv * (1.0f + ld((isq ? qn : kn) + d)));
    __syncthreads();
    float o = xn[d];
    if (d < 64) {
        const float ang = (float)pos * inv_freq[d & 31];
        const float c = cosf(ang), s = sinf(ang);
        o = d < 32 ? xn[d] * c - xn[d + 32] * s : xn[d - 32] * s + xn[d] * c;
    }
    if (isq) qout[(size_t)r * ATTN_QOUT + hb * 256 + d] = __float2bfloat16_rn(o);
    else {
        const int kh = hb - ATTN_NQ;
        const size_t kv_pos = (size_t)slot * maxpos + (size_t)(pos0 + r);
        kcache[(kv_pos * 2 + kh) * 256 + d] = __float2bfloat16_rn(o);
        vcache[(kv_pos * 2 + kh) * 256 + d] = __float2bfloat16_rn(vf[r * 512 + kh * 256 + d]);
    }
}

// Tree-masked GQA split-K attention (identical to attn_tc_b except tree keys pos0..pos0+m-1 use ancestor bitmask tree_msk[r]!).
extern "C" __global__ void __launch_bounds__(128) attn_tc_tree_b(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ hdr, int maxpos, int m_tree, const uint32_t* __restrict__ tree_msk, const int* __restrict__ sel, const int* __restrict__ ncomp,
        float* __restrict__ part, float* __restrict__ ml) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[ATK * KSTR];
    __shared__ __align__(16) bf16 sV[ATK * KSTR];
    __shared__ float sS[16][ATK + 1];
    __shared__ __align__(16) bf16 sP[16][ATK + 8];
    __shared__ float sA[16];
    const int split = blockIdx.x, kh = blockIdx.y, r = blockIdx.z, slot = hdr[0], pos0 = hdr[1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int comp = ncomp ? ncomp[r] : 0;
    const int n = comp > 0 ? 2048 + (pos0 + m_tree) - 4 * comp : (pos0 + m_tree);
    int nsplit, slen; attn_split(n, &nsplit, &slen);
    if (split >= nsplit) return;
    const int k0 = split * slen, k1 = min(n, k0 + slen);
    const int* sl = sel + (size_t)r * 512;
    const uint32_t msk = tree_msk[r];
    const bf16* kc = kcache + (size_t)slot * maxpos * 512;
    const bf16* vc = vcache + (size_t)slot * maxpos * 512;
    uint32_t qa[16][4];
    {
        const bf16* qb = q + (size_t)r * ATTN_QOUT + (size_t)kh * ATTN_QPKV * 256;
        const uint32_t* q0 = (const uint32_t*)(qb + (size_t)g * 256);
#pragma unroll
        for (int ks = 0; ks < 16; ks++) {
            qa[ks][0] = q0[ks * 8 + t4]; qa[ks][2] = q0[ks * 8 + 4 + t4];
            qa[ks][1] = 0u; qa[ks][3] = 0u;
        }
    }
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    const int srow = tid >> 3, scol = (tid & 7) * 4;
    float m_run = -INFINITY, l_run = 0.f;
    for (int c0 = k0; c0 < k1; c0 += ATK) {
        const int cn = min(ATK, k1 - c0);
        for (int i = tid; i < ATK * 32; i += 128) {
            const int kk = i >> 5, pc = i & 31;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < cn) {
                const int tt = c0 + kk;
                const int key = comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt;
                const size_t off = ((size_t)key * 2 + kh) * 256 + pc * 8;
                kv = __ldcg((const uint4*)(kc + off)); vv = __ldcg((const uint4*)(vc + off));
            }
            *(uint4*)(sK + kk * KSTR + pc * 8) = kv; *(uint4*)(sV + kk * KSTR + pc * 8) = vv;
        }
        __syncthreads();
        {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* kr = (const uint32_t*)(sK + (warp * 8 + g) * KSTR);
#pragma unroll
            for (int ks = 0; ks < 16; ks++) mma_bf16(c, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], kr[ks * 8 + t4], kr[ks * 8 + 4 + t4]);
            const int col = warp * 8 + 2 * t4;
            sS[g][col] = c[0]; sS[g][col + 1] = c[1]; sS[g + 8][col] = c[2]; sS[g + 8][col + 1] = c[3];
        }
        __syncthreads();
        {
            float sv[4], mc = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int kk = scol + j;
                bool ok = kk < cn;
                if (ok) {
                    const int tt = c0 + kk;
                    const int key = comp > 0 ? (tt < 2048 ? 4 * sl[tt >> 2] + (tt & 3) : 4 * comp + tt - 2048) : tt;
                    if (key >= pos0) ok = ((msk >> (key - pos0)) & 1u) != 0u;
                }
                sv[j] = ok ? sS[srow][kk] * 0.0625f : -INFINITY;
                mc = fmaxf(mc, sv[j]);
            }
            mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 1)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 2)); mc = fmaxf(mc, __shfl_xor_sync(0xffffffffu, mc, 4));
            const bool has = mc > -1e30f;
            const float mn = has ? fmaxf(m_run, mc) : m_run, alpha = has ? expf(m_run - mn) : 1.f;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) { const float p = has ? expf(sv[j] - mn) : 0.f; ps += p; sP[srow][scol + j] = __float2bfloat16_rn(p); }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1); ps += __shfl_xor_sync(0xffffffffu, ps, 2); ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            if (has) { l_run = l_run * alpha + ps; m_run = mn; }
            if ((tid & 7) == 0) sA[srow] = alpha;
        }
        __syncthreads();
        {
            const float a0 = sA[g], a1 = sA[g + 8];
#pragma unroll
            for (int i = 0; i < 8; i++) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
#pragma unroll
            for (int ks = 0; ks < ATK / 16; ks++) {
                const uint32_t pa0 = *(const uint32_t*)&sP[g][ks * 16 + 2 * t4], pa1 = *(const uint32_t*)&sP[g + 8][ks * 16 + 2 * t4];
                const uint32_t pa2 = *(const uint32_t*)&sP[g][ks * 16 + 8 + 2 * t4], pa3 = *(const uint32_t*)&sP[g + 8][ks * 16 + 8 + 2 * t4];
                const unsigned short* v0 = (const unsigned short*)(sV + (ks * 16 + 2 * t4) * KSTR);
#pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    const int d = warp * 64 + nt * 8 + g;
                    const uint32_t b0 = (uint32_t)v0[d] | ((uint32_t)v0[KSTR + d] << 16);
                    const uint32_t b1 = (uint32_t)v0[8 * KSTR + d] | ((uint32_t)v0[9 * KSTR + d] << 16);
                    mma_bf16(o[nt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pb = (((size_t)r * 2 + kh) * 16 + split) * 16;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
        const int d = warp * 64 + nt * 8 + 2 * t4;
        *(float2*)(part + (pb + g) * 256 + d) = make_float2(o[nt][0], o[nt][1]);
        *(float2*)(part + (pb + g + 8) * 256 + d) = make_float2(o[nt][2], o[nt][3]);
    }
    if ((tid & 7) == 0) { ml[(pb + srow) * 2] = m_run; ml[(pb + srow) * 2 + 1] = l_run; }
}

// Compact winning tree path KV entries in-place: pos0 + path[j] -> pos0 + j (safe in ascending j since path[j] >= j!).
// grid (n_attn, 1) x 256. Each block compacts one attention layer's kc, vc (and ikc if non-null).
struct AttnCompactEnt { bf16* kc; bf16* vc; bf16* ikc; bf16* pad; };
extern "C" __global__ void __launch_bounds__(256) attn_kv_compact_tree_b(const AttnCompactEnt* __restrict__ ents,
        int slot, int pos0, int maxpos, const int* __restrict__ path, int n) { PDL_ENTRY
    const int tid = threadIdx.x;
    const AttnCompactEnt e = ents[blockIdx.x];
    const size_t sb = (size_t)slot * maxpos;
    for (int j = 0; j < n; j++) {
        const int src_p = path[j];
        if (src_p != j) {
            const size_t src = (sb + (size_t)(pos0 + src_p)) * 512;
            const size_t dst = (sb + (size_t)(pos0 + j)) * 512;
            e.kc[dst + tid]       = e.kc[src + tid];
            e.kc[dst + 256 + tid] = e.kc[src + 256 + tid];
            e.vc[dst + tid]       = e.vc[src + tid];
            e.vc[dst + 256 + tid] = e.vc[src + 256 + tid];
            if (e.ikc && tid < 128) {
                e.ikc[(sb + (size_t)(pos0 + j)) * 128 + tid] = e.ikc[(sb + (size_t)(pos0 + src_p)) * 128 + tid];
            }
        }
    }
}

// Tree-aware QSA prep (identical to qsa_prep_b except RoPE uses rpos[r] and ikc writes to pos0 + r!).
extern "C" __global__ void __launch_bounds__(128) qsa_prep_tree_b(const float* __restrict__ iqk, const bf16* __restrict__ iqn,
        const float* __restrict__ inv_freq, const int* __restrict__ rpos, const int* __restrict__ hdr, int maxpos,
        bf16* __restrict__ iq, bf16* __restrict__ ikc) { PDL_ENTRY
    const int hb = blockIdx.x, d = threadIdx.x, r = blockIdx.y, pos = rpos[r], slot = hdr[0], pos0 = hdr[1];
    if (hb == 4) {
        ikc[((size_t)slot * maxpos + (size_t)(pos0 + r)) * 128 + d] = __float2bfloat16_rn(iqk[(size_t)r * 640 + 512 + d]);
        return;
    }
    const float x = bfr(iqk[(size_t)r * 640 + hb * 128 + d]);
    const float ss = block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
    __shared__ float xn[128];
    xn[d] = bfr(x * rinv * (1.0f + ld(iqn + d)));
    __syncthreads();
    iq[(size_t)r * 512 + hb * 128 + d] = __float2bfloat16_rn(rope128(xn, d, pos, inv_freq));
}

// ---------------- opt-dec2 FERRITE_GDN_PF bit 1: latency-trimmed lazy FP16 GDN scan (bit-identical to gdn_lazy_scan_k4_h16_b) ----------------
// Same arithmetic in the same order; only the loads move. The FP16 state and the first pending row of the previous pass (neither
// is written by an earlier kernel of this pass) are read BEFORE griddepcontrol.wait, so their latency overlaps the predecessor
// chain, and every row's inputs (k / g / delta of a pending row; q / k / g / beta / v of a current row) are loaded into
// registers one row ahead, so the per-token loop never waits on a global load. SMEM stays at the original 3.3 KB (a bigger
// static footprint delayed the early PDL launch in multi-slot passes: the SM had to drain to change its carveout).
extern "C" __global__ void __launch_bounds__(256, 2) gdn_lazy_scan_h16_pf_b(
        const bf16* __restrict__ act, const float* __restrict__ qbuf, const float* __restrict__ kbuf,
        const float* __restrict__ gbuf, const float* __restrict__ bbuf, __half* __restrict__ state, const int* __restrict__ seg,
        float* __restrict__ dbuf, bf16* __restrict__ ybuf, int verify,
        const float* __restrict__ pgbuf, const float* __restrict__ pdbuf, const float* __restrict__ pkbuf,
        const int* __restrict__ pend) {
    PDL_LAUNCH;
    const int rowround = verify & 2;
    const int racefix = verify & 4;
    __shared__ float s_dl0[32], s_dl1[32];
    verify &= 1;
    const int hv = blockIdx.x, hk = hv / GDN_VPK;
    const int half = blockIdx.y & 1, si = blockIdx.y >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j2 = half * 64 + lane * 2;
    const int k0 = warp * 16;
    // seg / pend come from this pass's host upload (stream-ordered before the graph), not from a predecessor kernel
    const int r0 = seg[3 * si], r1 = seg[3 * si + 1], slot = seg[3 * si + 2];
    __shared__ __align__(16) float qs[128];
    __shared__ __align__(16) float ks[128];
    __shared__ float s_red0[8][32], s_red1[8][32];
    __half* Sg = state + (size_t)slot * GDN_NV * 128 * 128 + (size_t)hv * 128 * 128 + j2;
    float St0[16], St1[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(Sg + (k0 + i) * 128);
        const float2 f2 = __half22float2(h2);
        St0[i] = f2.x; St1[i] = f2.y;
    }
    int pr0 = 0, pn = 0;
    if (pend) { pr0 = pend[2 * slot]; pn = pend[2 * slot + 1]; }
    // pending-row prefetch registers: k element (tid < 128), g, delta pair
    float nk = 0.f, ng = 0.f; float2 ndj = make_float2(0.f, 0.f);
    if (pn > 0) {
        if (tid < 128) nk = pkbuf[(size_t)pr0 * 2048 + hk * 128 + tid];
        ng = pgbuf[pr0 * GDN_NV + hv];
        ndj = *reinterpret_cast<const float2*>(pdbuf + (size_t)pr0 * GDN_VDIM + hv * 128 + j2);
    }
    PDL_WAIT;
    if (pn > 0) {
        for (int r = pr0; r < pr0 + pn; r++) {
            if (tid < 128) ks[tid] = nk;
            const float g = ng;
            const float2 dj = ndj;
            if (r + 1 < pr0 + pn) {
                if (tid < 128) nk = pkbuf[(size_t)(r + 1) * 2048 + hk * 128 + tid];
                ng = pgbuf[(r + 1) * GDN_NV + hv];
                ndj = *reinterpret_cast<const float2*>(pdbuf + (size_t)(r + 1) * GDN_VDIM + hv * 128 + j2);
            }
            __syncthreads();
#pragma unroll
            for (int i4 = 0; i4 < 4; i4++) {
                const float4 k4 = lds4v(ks + k0 + 4 * i4);
                St0[4 * i4]     = fmaf(k4.x, dj.x, St0[4 * i4] * g);     St1[4 * i4]     = fmaf(k4.x, dj.y, St1[4 * i4] * g);
                St0[4 * i4 + 1] = fmaf(k4.y, dj.x, St0[4 * i4 + 1] * g); St1[4 * i4 + 1] = fmaf(k4.y, dj.y, St1[4 * i4 + 1] * g);
                St0[4 * i4 + 2] = fmaf(k4.z, dj.x, St0[4 * i4 + 2] * g); St1[4 * i4 + 2] = fmaf(k4.z, dj.y, St1[4 * i4 + 2] * g);
                St0[4 * i4 + 3] = fmaf(k4.w, dj.x, St0[4 * i4 + 3] * g); St1[4 * i4 + 3] = fmaf(k4.w, dj.y, St1[4 * i4 + 3] * g);
            }
            if (rowround) {
#pragma unroll
                for (int i = 0; i < 16; i++) { const float2 f2 = __half22float2(__floats2half2_rn(St0[i], St1[i])); St0[i] = f2.x; St1[i] = f2.y; }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            *reinterpret_cast<__half2*>(Sg + (k0 + i) * 128) = __floats2half2_rn(St0[i], St1[i]);
        }
    }
    // current-row prefetch registers: q (tid < 128) or k (tid >= 128) element, g, beta, v pair (warp 0)
    float nqk = 0.f, cg = 0.f, cb = 0.f; float2 cv = make_float2(0.f, 0.f);
    if (r0 < r1) {
        nqk = tid < 128 ? qbuf[(size_t)r0 * 2048 + hk * 128 + tid] : kbuf[(size_t)r0 * 2048 + hk * 128 + (tid - 128)];
        cg = gbuf[r0 * GDN_NV + hv]; cb = bbuf[r0 * GDN_NV + hv];
        if (warp == 0) {
            const uint32_t vp = *reinterpret_cast<const uint32_t*>(act + (size_t)r0 * SD + 4096 + hv * 128 + j2);
            cv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vp));
        }
    }
    for (int r = r0; r < r1; r++) {
        if (tid < 128) qs[tid] = nqk; else ks[tid - 128] = nqk;
        const float g = cg, beta = cb;
        const float vj0 = warp == 0 ? cv.x : 0.f, vj1 = warp == 0 ? cv.y : 0.f;
        if (r + 1 < r1) {
            nqk = tid < 128 ? qbuf[(size_t)(r + 1) * 2048 + hk * 128 + tid] : kbuf[(size_t)(r + 1) * 2048 + hk * 128 + (tid - 128)];
            cg = gbuf[(r + 1) * GDN_NV + hv]; cb = bbuf[(r + 1) * GDN_NV + hv];
            if (warp == 0) {
                const uint32_t vp = *reinterpret_cast<const uint32_t*>(act + (size_t)(r + 1) * SD + 4096 + hv * 128 + j2);
                cv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vp));
            }
        }
        __syncthreads();
        float kvs0 = 0.f, kvs1 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4);
            St0[4 * i4]     *= g; kvs0 = fmaf(St0[4 * i4],     k4.x, kvs0); St1[4 * i4]     *= g; kvs1 = fmaf(St1[4 * i4],     k4.x, kvs1);
            St0[4 * i4 + 1] *= g; kvs0 = fmaf(St0[4 * i4 + 1], k4.y, kvs0); St1[4 * i4 + 1] *= g; kvs1 = fmaf(St1[4 * i4 + 1], k4.y, kvs1);
            St0[4 * i4 + 2] *= g; kvs0 = fmaf(St0[4 * i4 + 2], k4.z, kvs0); St1[4 * i4 + 2] *= g; kvs1 = fmaf(St1[4 * i4 + 2], k4.z, kvs1);
            St0[4 * i4 + 3] *= g; kvs0 = fmaf(St0[4 * i4 + 3], k4.w, kvs0); St1[4 * i4 + 3] *= g; kvs1 = fmaf(St1[4 * i4 + 3], k4.w, kvs1);
        }
        s_red0[warp][lane] = kvs0;
        s_red1[warp][lane] = kvs1;
        __syncthreads();
        if (warp == 0) {
            float tk0 = 0.f, tk1 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { tk0 += s_red0[w][lane]; tk1 += s_red1[w][lane]; }
            const float d0 = (vj0 - tk0) * beta, d1 = (vj1 - tk1) * beta;
            s_red0[0][lane] = d0; s_red1[0][lane] = d1;
            s_dl0[lane] = d0; s_dl1[lane] = d1;
            if (dbuf) *reinterpret_cast<float2*>(dbuf + (size_t)r * GDN_VDIM + hv * 128 + j2) = make_float2(d0, d1);
        }
        __syncthreads();
        const float d0 = racefix ? s_dl0[lane] : s_red0[0][lane], d1 = racefix ? s_dl1[lane] : s_red1[0][lane];
        float y0 = 0.f, y1 = 0.f;
#pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            const float4 k4 = lds4v(ks + k0 + 4 * i4), q4 = lds4v(qs + k0 + 4 * i4);
            St0[4 * i4]     = fmaf(k4.x, d0, St0[4 * i4]);     y0 = fmaf(St0[4 * i4],     q4.x, y0);
            St0[4 * i4 + 1] = fmaf(k4.y, d0, St0[4 * i4 + 1]); y0 = fmaf(St0[4 * i4 + 1], q4.y, y0);
            St0[4 * i4 + 2] = fmaf(k4.z, d0, St0[4 * i4 + 2]); y0 = fmaf(St0[4 * i4 + 2], q4.z, y0);
            St0[4 * i4 + 3] = fmaf(k4.w, d0, St0[4 * i4 + 3]); y0 = fmaf(St0[4 * i4 + 3], q4.w, y0);
            St1[4 * i4]     = fmaf(k4.x, d1, St1[4 * i4]);     y1 = fmaf(St1[4 * i4],     q4.x, y1);
            St1[4 * i4 + 1] = fmaf(k4.y, d1, St1[4 * i4 + 1]); y1 = fmaf(St1[4 * i4 + 1], q4.y, y1);
            St1[4 * i4 + 2] = fmaf(k4.z, d1, St1[4 * i4 + 2]); y1 = fmaf(St1[4 * i4 + 2], q4.z, y1);
            St1[4 * i4 + 3] = fmaf(k4.w, d1, St1[4 * i4 + 3]); y1 = fmaf(St1[4 * i4 + 3], q4.w, y1);
        }
        s_red0[warp][lane] = y0;
        s_red1[warp][lane] = y1;
        __syncthreads();
        if (warp == 0) {
            float ty0 = 0.f, ty1 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) { ty0 += s_red0[w][lane]; ty1 += s_red1[w][lane]; }
            *reinterpret_cast<uint32_t*>(ybuf + (size_t)r * GDN_VDIM + hv * 128 + j2) = pk2(ty0, ty1);
        }
        if (rowround && r + 1 < r1) {
#pragma unroll
            for (int i = 0; i < 16; i++) { const float2 f2 = __half22float2(__floats2half2_rn(St0[i], St1[i])); St0[i] = f2.x; St1[i] = f2.y; }
        }
        __syncthreads();
    }
    if (!verify) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            *reinterpret_cast<__half2*>(Sg + (k0 + i) * 128) = __floats2half2_rn(St0[i], St1[i]);
        }
    }
}
// opt-dec2 FERRITE_GDN_PF bit 2: gdn_conv_v4_b with the conv weights and the slot's conv state read before griddepcontrol.wait
// (neither is written by an earlier kernel of this pass) and every row of a short segment (<= 8) loaded in one batch after it.
// 64-thread blocks (grid (SD/256, nseg)) spread the rows over more SMs. Per-channel arithmetic identical -> bit-identical.
extern "C" __global__ void __launch_bounds__(64) gdn_conv_v4_pf_b(const bf16* __restrict__ P, bf16* __restrict__ cstate, const bf16* __restrict__ cw,
        bf16* __restrict__ act, const int* __restrict__ seg, bf16* __restrict__ curb, int verify) {
    PDL_LAUNCH;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int r0 = seg[3 * blockIdx.y], r1 = seg[3 * blockIdx.y + 1], slot = seg[3 * blockIdx.y + 2];
    bf16* st = cstate + (size_t)slot * 3 * SD;
    auto unp4 = [](uint2 v, float* f) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    };
    auto pck4 = [](const float* f) -> uint2 {
        const __nv_bfloat162 a = __floats2bfloat162_rn(f[0], f[1]);
        const __nv_bfloat162 b = __floats2bfloat162_rn(f[2], f[3]);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    };
    const bool on = c < SD;
    uint4 wa = make_uint4(0, 0, 0, 0), wb = wa;
    uint2 s0 = make_uint2(0, 0), s1 = s0, s2 = s0;
    if (on) {
        wa = *reinterpret_cast<const uint4*>(cw + c * 4); wb = *reinterpret_cast<const uint4*>(cw + c * 4 + 8);
        s0 = *reinterpret_cast<const uint2*>(st + c); s1 = *reinterpret_cast<const uint2*>(st + SD + c); s2 = *reinterpret_cast<const uint2*>(st + 2 * SD + c);
    }
    PDL_WAIT;
    if (!on) return;
    float w[16];
    unp4(make_uint2(wa.x, wa.y), w); unp4(make_uint2(wa.z, wa.w), w + 4);
    unp4(make_uint2(wb.x, wb.y), w + 8); unp4(make_uint2(wb.z, wb.w), w + 12);
    float x0[4], x1[4], x2[4];
    unp4(s0, x0); unp4(s1, x1); unp4(s2, x2);
    const int nr = r1 - r0;
    auto row = [&](int r, uint2 raw) {
        float cur[4], o[4];
        unp4(raw, cur);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            float acc = w[4 * e] * x0[e];
            acc += w[4 * e + 1] * x1[e];
            acc += w[4 * e + 2] * x2[e];
            acc += w[4 * e + 3] * cur[e];
            o[e] = acc / (1.0f + expf(-acc));
            x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = cur[e];
        }
        *reinterpret_cast<uint2*>(act + (size_t)r * SD + c) = pck4(o);
        if (curb) *reinterpret_cast<uint2*>(curb + (size_t)r * SD + c) = raw;
    };
    if (nr <= 8) {
        uint2 pre[8];
#pragma unroll
        for (int i = 0; i < 8; i++) if (i < nr) pre[i] = *reinterpret_cast<const uint2*>(P + (size_t)(r0 + i) * SD + c);
#pragma unroll
        for (int i = 0; i < 8; i++) if (i < nr) row(r0 + i, pre[i]);
    } else {
        for (int r = r0; r < r1; r++) row(r, *reinterpret_cast<const uint2*>(P + (size_t)r * SD + c));
    }
    if (!verify) {
        *reinterpret_cast<uint2*>(st + c) = pck4(x0);
        *reinterpret_cast<uint2*>(st + SD + c) = pck4(x1);
        *reinterpret_cast<uint2*>(st + 2 * SD + c) = pck4(x2);
    }
}
// opt-dec2 FERRITE_HCWB_PF=1: hc_wb_norm_s4_b with every input of the thread loaded in one batch before the arithmetic (the MoE
// combine's 9 slot loads per element were a chain of dependent-latency L2 round trips: 36 per thread) and the norm weights read
// before griddepcontrol.wait. Arithmetic and its order are unchanged -> bit-identical.
extern "C" __global__ void __launch_bounds__(512) hc_wb_norm_s4p_b(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ slots, const float* __restrict__ wts, int nslots, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, bf16* __restrict__ normed) {
    PDL_LAUNCH;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const size_t base = (size_t)r * SD + (size_t)s * D;
    float nwv[4];
#pragma unroll
    for (int k = 0; k < 4; k++) nwv[k] = ld(nw + (size_t)s * D + tid + k * 512);
    PDL_WAIT;
    const float injs = inj[r * 4 + s];
    float hin[4], b[4];
#pragma unroll
    for (int k = 0; k < 4; k++) hin[k] = ld(h + base + tid + k * 512);
    if (branch_bf) {
#pragma unroll
        for (int k = 0; k < 4; k++) b[k] = ld(branch_bf + (size_t)r * D + tid + k * 512);
    } else if (nslots == MOE_NSLOTS) {
        float v[4][MOE_NSLOTS], wv[MOE_NSLOTS];
#pragma unroll
        for (int j = 0; j < MOE_NSLOTS; j++) wv[j] = wts[r * MOE_NSLOTS + j];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int d = tid + k * 512;
#pragma unroll
            for (int j = 0; j < MOE_NSLOTS; j++) {
                if (sb && j < MOE_TOPK) v[k][j] = ld(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else if (sd_bf && j == MOE_TOPK) v[k][j] = ld(sd_bf + (size_t)r * D + d);
                else v[k][j] = bfr(slots[((size_t)r * MOE_NSLOTS + j) * D + d]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < MOE_NSLOTS; j++) a += v[k][j] * wv[j];
            b[k] = bfr(a);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int d = tid + k * 512;
            float a = 0.f;
            for (int j = 0; j < nslots; j++) {
                float v;
                if (sb && j < MOE_TOPK) v = ld(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else if (sd_bf && j == MOE_TOPK) v = ld(sd_bf + (size_t)r * D + d);
                else v = bfr(slots[((size_t)r * MOE_NSLOTS + j) * D + d]);
                a += v * wts[r * MOE_NSLOTS + j];
            }
            b[k] = bfr(a);
        }
    }
    float vals[4], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int d = tid + k * 512;
        const float hv = bfr(hin[k] + bfr(b[k] * injs));
        h[base + d] = __float2bfloat16_rn(hv);
        vals[k] = hv;
        ss += hv * hv;
    }
    const float rinv = 1.0f / sqrtf(block_sum(ss) / D + 1e-6f);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int d = tid + k * 512;
        normed[base + d] = __float2bfloat16_rn(vals[k] * rinv * (1.0f + nwv[k]));
    }
}
