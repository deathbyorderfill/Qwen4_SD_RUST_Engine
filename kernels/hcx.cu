// ferrite-qwen4: prefill kernels behind FERRITE_HCX (see src/tc.rs HCX_DEFAULT, src/model.rs) and hc-bench measurement kernels.
// The production kernels here reproduce the arithmetic of their fwdb.cu originals bit for bit: same operations, same
// rounding points, same summation trees. Only the thread geometry differs.
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"

#define D 2048
#define S 4
#define SD 8192
#define MOE_TOPK 8
#define MOE_NSLOTS 9
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float xbfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float xsigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float xlo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float xhi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t xpack(float a, float b) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
__device__ __forceinline__ uint4 xld(const bf16* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void xst(bf16* p, uint4 v) { *reinterpret_cast<uint4*>(p) = v; }
// 8 bf16 -> 8 floats
__device__ __forceinline__ void xun(const uint4 v, float* f) {
    f[0] = xlo(v.x); f[1] = xhi(v.x); f[2] = xlo(v.y); f[3] = xhi(v.y);
    f[4] = xlo(v.z); f[5] = xhi(v.z); f[6] = xlo(v.w); f[7] = xhi(v.w);
}
__device__ __forceinline__ uint4 xpk(const float* f) {
    uint4 v; v.x = xpack(f[0], f[1]); v.y = xpack(f[2], f[3]); v.z = xpack(f[4], f[5]); v.w = xpack(f[6], f[7]);
    return v;
}

// ---------------- measurement kernels (hc-bench only) ----------------
// DRAM write probe. mode 0: each thread stores 16 B, four threads fill one 64 B line; 1: one thread stores a whole 64 B line
// (4 x 16 B back to back); 2: 2 B stores, 32 threads per line; 3: mode 1 after reading the line first.
extern "C" __global__ void __launch_bounds__(512) hx_wtest(uint32_t* __restrict__ dst, size_t nbytes, int mode) {
    const size_t gt = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    if (mode == 0) {
        for (size_t i = gt; i < nbytes / 16; i += nt) { uint4 v; v.x = v.y = v.z = v.w = (uint32_t)i; *reinterpret_cast<uint4*>(dst + i * 4) = v; }
    } else if (mode == 1 || mode == 3) {
        for (size_t i = gt; i < nbytes / 64; i += nt) {
            uint4 v; v.x = v.y = v.z = v.w = (uint32_t)i;
            uint4* p = reinterpret_cast<uint4*>(dst + i * 16);
            if (mode == 3) { const uint4 o = p[0]; v.x += o.x; }
            p[0] = v; p[1] = v; p[2] = v; p[3] = v;
        }
    } else {
        unsigned short* d2 = reinterpret_cast<unsigned short*>(dst);
        for (size_t i = gt; i < nbytes / 2; i += nt) d2[i] = (unsigned short)i;
    }
}

// hc_wb_norm_b with parts switched off (abl bits: 1 no normed store, 2 no h store, 4 no inject, 8 no norm reduction
// (rinv = 1), 16 no h load, 32 no branch/slot loads). abl = 0 is the original kernel's arithmetic.
__device__ float hx_block_sum(float v) {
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
__device__ __forceinline__ float xl(const bf16* p) { return __bfloat162float(*p); }
extern "C" __global__ void __launch_bounds__(1024) hc_wb_abl(bf16* __restrict__ h, const bf16* __restrict__ branch_bf,
        const float* __restrict__ wts, const float* __restrict__ inj,
        const bf16* __restrict__ sb, const bf16* __restrict__ sd_bf, const bf16* __restrict__ nw, bf16* __restrict__ normed,
        const bf16* __restrict__ inj_w, float* __restrict__ inj_out, int abl) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t ro = (size_t)r * SD;
    float b[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int d = tid + k * 1024;
        if (abl & 32) b[k] = 0.25f;
        else if (branch_bf) {
            b[k] = xl(branch_bf + (size_t)r * D + d);
        } else {
            float a = 0.f;
            for (int j = 0; j < MOE_NSLOTS; j++) {
                float v;
                if (j < MOE_TOPK) v = xl(sb + ((size_t)r * MOE_TOPK + j) * D + d);
                else v = xl(sd_bf + (size_t)r * D + d);
                a += v * wts[r * MOE_NSLOTS + j];
            }
            b[k] = xbfr(a);
        }
    }
    const float injs[4] = {inj[r * 4 + 0], inj[r * 4 + 1], inj[r * 4 + 2], inj[r * 4 + 3]};
    float ia0 = 0.f, ia1 = 0.f, ia2 = 0.f, ia3 = 0.f;
#pragma unroll
    for (int s = 0; s < S; s++) {
        const size_t so = (size_t)s * D;
        const float l0 = (abl & 16) ? 0.5f : xl(h + ro + so + tid), l1 = (abl & 16) ? 0.5f : xl(h + ro + so + tid + 1024);
        const float h0 = xbfr(l0 + xbfr(b[0] * injs[s]));
        const float h1 = xbfr(l1 + xbfr(b[1] * injs[s]));
        if (!(abl & 2)) {
            h[ro + so + tid] = __float2bfloat16_rn(h0);
            h[ro + so + tid + 1024] = __float2bfloat16_rn(h1);
        }
        const float ss = (abl & 8) ? 2048.f : hx_block_sum(h0 * h0 + h1 * h1);
        const float rinv = 1.0f / sqrtf(ss / D + 1e-6f);
        const bf16 n0 = __float2bfloat16_rn(h0 * rinv * (1.0f + xl(nw + so + tid)));
        const bf16 n1 = __float2bfloat16_rn(h1 * rinv * (1.0f + xl(nw + so + tid + 1024)));
        if (!(abl & 1)) {
            normed[ro + so + tid] = n0;
            normed[ro + so + tid + 1024] = n1;
        }
        if (inj_w && !(abl & 4)) {
            const float nf0 = __bfloat162float(n0), nf1 = __bfloat162float(n1);
            const size_t o0 = so + tid, o1 = so + tid + 1024;
            ia0 = fmaf(nf0, xl(inj_w + (size_t)0 * SD + o0), fmaf(nf1, xl(inj_w + (size_t)0 * SD + o1), ia0));
            ia1 = fmaf(nf0, xl(inj_w + (size_t)1 * SD + o0), fmaf(nf1, xl(inj_w + (size_t)1 * SD + o1), ia1));
            ia2 = fmaf(nf0, xl(inj_w + (size_t)2 * SD + o0), fmaf(nf1, xl(inj_w + (size_t)2 * SD + o1), ia2));
            ia3 = fmaf(nf0, xl(inj_w + (size_t)3 * SD + o0), fmaf(nf1, xl(inj_w + (size_t)3 * SD + o1), ia3));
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
            const float v = xbfr(xbfr(sv) / 4.0f);
            inj_out[r * 4 + tid] = xbfr(2.0f * xbfr(xsigm(v)));
        }
    }
}

// ---------------- FERRITE_HCX bit 2: PLE apply without the row-sequential loop ----------------
// ple_apply_b walks the rows of a segment one after the other in 4 blocks (one per stream), because the causal
// conv reads the normed gated values `nr` of rows r-9, r-6, r-3. But nr of a row depends only on that row's own
// inputs, never on the conv output. So: ple_nr_x computes nr for every (row, stream) in parallel (same reductions,
// same expressions), then ple_conv_x applies conv + SiLU + residual for every element in parallel, reading the taps
// from the nr buffer (or from the slot's tail for the first 9 rows), then ple_tail_x refreshes the tail.
// Requires one segment of >= 9 rows starting at row 0. grid (4, M) x 1024
extern "C" __global__ void __launch_bounds__(1024) ple_nr_x(const bf16* __restrict__ h, const float* __restrict__ keys, const float* __restrict__ vals,
        const bf16* __restrict__ norm_key, const bf16* __restrict__ norm_query, const bf16* __restrict__ norm_conv,
        bf16* __restrict__ nrb, float* __restrict__ sgb) { PDL_ENTRY
    const int s = blockIdx.x, r = blockIdx.y;
    const bf16* hr = h + (size_t)r * SD;
    const float* kr = keys + (size_t)r * SD;
    const float* vr = vals + (size_t)r * D;
    float kss = 0.f, qss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float k = xbfr(kr[s * D + d]), q = xl(hr + s * D + d); kss += k * k; qss += q * q; }
    kss = hx_block_sum(kss); qss = hx_block_sum(qss);
    const float krinv = 1.0f / sqrtf(kss / D + 1e-6f), qrinv = 1.0f / sqrtf(qss / D + 1e-6f);
    float dot = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int e = s * D + d;
        const float kn = xbfr(xbfr(kr[e]) * krinv * (1.0f + xl(norm_key + e)));
        const float qn = xbfr(xl(hr + e) * qrinv * (1.0f + xl(norm_query + e)));
        dot += xbfr(kn * qn);
    }
    dot = hx_block_sum(dot);
    float gate = xbfr(dot / sqrtf((float)D));
    gate = gate == 0.f ? 0.f : xbfr(copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate));
    const float sg = xbfr(xsigm(gate));
    float gss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float gv = xbfr(sg * xbfr(vr[d])); gss += gv * gv; }
    gss = hx_block_sum(gss);
    const float grinv = 1.0f / sqrtf(gss / D + 1e-6f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int e = s * D + d;
        const float gv = xbfr(sg * xbfr(vr[d]));
        const float nr = xbfr(gv * grinv * (1.0f + xl(norm_conv + e)));
        nrb[(size_t)r * SD + e] = __float2bfloat16_rn(nr);
    }
    if (threadIdx.x == 0) sgb[r * 4 + s] = sg;
}
// grid (SD / 256, M) x 256
extern "C" __global__ void __launch_bounds__(256) ple_conv_x(bf16* __restrict__ h, const float* __restrict__ vals, const bf16* __restrict__ cw,
        const bf16* __restrict__ tails, const bf16* __restrict__ nrb, const float* __restrict__ sgb) { PDL_ENTRY
    const int e = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y, s = e / D, d = e % D;
    const float sg = sgb[r * 4 + s];
    const float gv = xbfr(sg * xbfr(vals[(size_t)r * D + d]));
    const float nr = xl(nrb + (size_t)r * SD + e);
    // tap of row q: nr of that row, or the slot's tail (rows -9..-1 of the segment live in tails[0..8])
    const float t0 = r >= 9 ? xl(nrb + (size_t)(r - 9) * SD + e) : xl(tails + (size_t)r * SD + e);
    const float t3 = r >= 6 ? xl(nrb + (size_t)(r - 6) * SD + e) : xl(tails + (size_t)(r + 3) * SD + e);
    const float t6 = r >= 3 ? xl(nrb + (size_t)(r - 3) * SD + e) : xl(tails + (size_t)(r + 6) * SD + e);
    float acc = xl(cw + e * 4 + 0) * t0;
    acc += xl(cw + e * 4 + 1) * t3;
    acc += xl(cw + e * 4 + 2) * t6;
    acc += xl(cw + e * 4 + 3) * nr;
    const float a = xbfr(acc);
    const float ple = xbfr(gv + xbfr(a / (1.0f + expf(-a))));
    h[(size_t)r * SD + e] = __float2bfloat16_rn(xl(h + (size_t)r * SD + e) + ple);
}
// tails[t] = nr of row M - 9 + t. grid (SD / 256) x 256
extern "C" __global__ void __launch_bounds__(256) ple_tail_x(bf16* __restrict__ tails, const bf16* __restrict__ nrb, int M) { PDL_ENTRY
    const int e = blockIdx.x * 256 + threadIdx.x;
#pragma unroll
    for (int t = 0; t < 9; t++) tails[(size_t)t * SD + e] = nrb[(size_t)(M - 9 + t) * SD + e];
}
