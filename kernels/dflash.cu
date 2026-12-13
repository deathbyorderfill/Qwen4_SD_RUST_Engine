// ferrite-qwen4: native CUDA kernels for DFlash2DraftModel
// (5 layers, D=2048, I=6144, 16Q/2KV x 128, sliding_window=2048, grouped 2-tap conv G=16, CandidateSelector rank=256 top_k=16).
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"

#define DF_D 2048
#define DF_I 6144
#define DF_NQ 16
#define DF_NKV 2
#define DF_HD 128
#define DF_WIN 2048
#define DF_TOPK 16
#define DF_RANK 256
#define DF_NG 128
typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

__device__ float df_block_sum(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    if (w == 0) {
        t = l < nw ? red[l] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (l == 0) red[0] = t;
    }
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

__device__ float df_block_max(float v) {
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = l < nw ? red[l] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (l == 0) red[0] = t;
    }
    __syncthreads();
    float r = red[0];
    __syncthreads();
    return r;
}

// Copy tapped layer mixed [M, 2048] into cat [M, 5 * 2048] at offset tap_idx * 2048. grid (8, M) x 256
extern "C" __global__ void df_tap_copy(const bf16* __restrict__ mixed, bf16* __restrict__ cat, int tap_idx) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d < DF_D) cat[(size_t)r * (5 * DF_D) + tap_idx * DF_D + d] = mixed[(size_t)r * DF_D + d];
}

// Gather committed rows of cat [M, 10240] by idx [N] -> dst [N, 10240]. grid (40, N) x 256
extern "C" __global__ void df_gather_cat(const bf16* __restrict__ src, const int* __restrict__ idx, bf16* __restrict__ dst) { PDL_ENTRY
    const int e = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (e < 5 * DF_D) dst[(size_t)i * (5 * DF_D) + e] = src[(size_t)idx[i] * (5 * DF_D) + e];
}

// Standard RMSNorm (w, NOT 1+w) from F32 [N, 2048] -> BF16 [N, 2048]. grid N x 256
extern "C" __global__ void __launch_bounds__(256) df_rmsnorm_f32(const float* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out) { PDL_ENTRY
    const int r = blockIdx.x;
    const float* xr = x + (size_t)r * DF_D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < DF_D; d += 256) { float v = xr[d]; ss += v * v; }
    ss = df_block_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / DF_D + 1e-6f);
    for (int d = threadIdx.x; d < DF_D; d += 256) out[(size_t)r * DF_D + d] = __float2bfloat16_rn(xr[d] * rinv * ld(w + d));
}

// Standard RMSNorm from BF16 [N, 2048] -> BF16 [N, 2048] (and optionally copy to res if res != null). grid N x 256
extern "C" __global__ void __launch_bounds__(256) df_rmsnorm_bf16(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out, bf16* __restrict__ res) { PDL_ENTRY
    const int r = blockIdx.x;
    const bf16* xr = x + (size_t)r * DF_D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < DF_D; d += 256) { float v = ld(xr + d); ss += v * v; }
    ss = df_block_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / DF_D + 1e-6f);
    for (int d = threadIdx.x; d < DF_D; d += 256) {
        const bf16 xb = xr[d];
        if (res) res[(size_t)r * DF_D + d] = xb;
        out[(size_t)r * DF_D + d] = __float2bfloat16_rn(__bfloat162float(xb) * rinv * ld(w + d));
    }
}

// Fused residual add + standard RMSNorm: res[r,d] += x[r,d]; out[r,d] = rmsnorm(res, w). grid N x 256
extern "C" __global__ void __launch_bounds__(256) df_add_rmsnorm(const bf16* __restrict__ x, bf16* __restrict__ res, const bf16* __restrict__ w, bf16* __restrict__ out) { PDL_ENTRY
    const int r = blockIdx.x;
    const bf16* xr = x + (size_t)r * DF_D;
    bf16* rr = res + (size_t)r * DF_D;
    float ss = 0.f;
    float vals[8];
    for (int k = 0; k < 8; k++) {
        const int d = threadIdx.x + k * 256;
        const float v = bfr(ld(rr + d) + ld(xr + d));
        vals[k] = v;
        rr[d] = __float2bfloat16_rn(v);
        ss += v * v;
    }
    ss = df_block_sum(ss);
    const float rinv = 1.0f / sqrtf(ss / DF_D + 1e-6f);
    for (int k = 0; k < 8; k++) {
        const int d = threadIdx.x + k * 256;
        out[(size_t)r * DF_D + d] = __float2bfloat16_rn(vals[k] * rinv * ld(w + d));
    }
}

// NeoX RoPE for full head_dim=128 (inv_freq [64])
__device__ __forceinline__ float df_rope128(const float* xn, int d, int pos, const float* inv_freq) {
    const float ang = (float)pos * inv_freq[d & 63];
    const float c = cosf(ang), s = sinf(ang);
    return d < 64 ? xn[d] * c - xn[d + 64] * s : xn[d - 64] * s + xn[d] * c;
}

// Write context K/V to draft layer ring-buffer cache: dk/dv [N, 256] f32 -> kcache/vcache [nslot, kv_cap, 2, 128] bf16. grid (2, N) x 128
extern "C" __global__ void __launch_bounds__(128) df_kv_write(const float* __restrict__ dk, const float* __restrict__ dv,
        const bf16* __restrict__ kn, const float* __restrict__ inv_freq, const int* __restrict__ rpos, const int* __restrict__ rslot,
        int kv_cap, bf16* __restrict__ kcache, bf16* __restrict__ vcache) { PDL_ENTRY
    const int kh = blockIdx.x, r = blockIdx.y, d = threadIdx.x, pos = rpos[r];
    const float x = dk[(size_t)r * 256 + kh * 128 + d];
    const float ss = df_block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
    __shared__ float xn[128];
    xn[d] = bfr(x * rinv * ld(kn + d));
    __syncthreads();
    const int spos = pos % kv_cap;
    const size_t base = ((size_t)rslot[r] * kv_cap + spos) * 256 + kh * 128 + d;
    kcache[base] = __float2bfloat16_rn(df_rope128(xn, d, pos, inv_freq));
    vcache[base] = __float2bfloat16_rn(dv[(size_t)r * 256 + kh * 128 + d]);
}

// Embed draft blocks [bs, B]: pos_in_blk == 0 uses anchor[b], else mask_id. grid (8, bs*B) x 256
extern "C" __global__ void df_embed_block(const bf16* __restrict__ E, const int* __restrict__ anchors, int mask_id, int B, bf16* __restrict__ out) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= DF_D) return;
    const int b = r / B, p = r % B;
    const size_t tok = (p == 0) ? (size_t)anchors[b] : (size_t)mask_id;
    out[(size_t)r * DF_D + d] = E[tok * DF_D + d];
}

// Grouped 2-tap dynamic depthwise conv across each block of B tokens (group_size=16, num_groups=128).
// coeff [M, 512] f32 = [M, 2(side), 2(tap), 128(group)]; base [2, 2, 2048] bf16; side in {0, 1}.
// x_f32 != 0: x is float*, else bf16*. grid (8, M) x 256
extern "C" __global__ void df_grouped_conv(const void* __restrict__ x, const float* __restrict__ coeff, const bf16* __restrict__ base,
        int B, int side, int x_f32, bf16* __restrict__ out) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= DF_D) return;
    const int g = d >> 4;
    const int p = r % B;
    const float c0 = ld(base + (side * 2 + 0) * DF_D + d) + coeff[(size_t)r * 512 + (side * 2 + 0) * DF_NG + g];
    const float c1 = ld(base + (side * 2 + 1) * DF_D + d) + coeff[(size_t)r * 512 + (side * 2 + 1) * DF_NG + g];
    float x0, x1 = 0.f;
    if (x_f32) {
        const float* xf = (const float*)x;
        x0 = bfr(xf[(size_t)r * DF_D + d]);
        if (p >= 1) x1 = bfr(xf[(size_t)(r - 1) * DF_D + d]);
    } else {
        const bf16* xb = (const bf16*)x;
        x0 = ld(xb + (size_t)r * DF_D + d);
        if (p >= 1) x1 = ld(xb + (size_t)(r - 1) * DF_D + d);
    }
    out[(size_t)r * DF_D + d] = __float2bfloat16_rn(c0 * x0 + c1 * x1);
}

// Draft attention prep: Q/K RMSNorm + NeoX RoPE (128 dims), write draft block K/V to ring-buffer cache. grid (18, M) x 128
extern "C" __global__ void __launch_bounds__(128) df_attn_prep(const float* __restrict__ dq, const float* __restrict__ dk, const float* __restrict__ dv,
        const bf16* __restrict__ qn, const bf16* __restrict__ kn, const float* __restrict__ inv_freq,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap,
        bf16* __restrict__ qout, bf16* __restrict__ kcache, bf16* __restrict__ vcache) { PDL_ENTRY
    const int hb = blockIdx.x, r = blockIdx.y, d = threadIdx.x, pos = rpos[r];
    const bool isq = hb < DF_NQ;
    const float x = isq ? dq[(size_t)r * DF_D + hb * 128 + d] : dk[(size_t)r * 256 + (hb - DF_NQ) * 128 + d];
    const float ss = df_block_sum(x * x);
    const float rinv = 1.0f / sqrtf(ss / 128.0f + 1e-6f);
    __shared__ float xn[128];
    xn[d] = bfr(x * rinv * ld((isq ? qn : kn) + d));
    __syncthreads();
    const float o = df_rope128(xn, d, pos, inv_freq);
    if (isq) {
        qout[(size_t)r * DF_D + hb * 128 + d] = __float2bfloat16_rn(o);
    } else {
        const int kh = hb - DF_NQ;
        const int spos = pos % kv_cap;
        const size_t base = ((size_t)rslot[r] * kv_cap + spos) * 256 + kh * 128 + d;
        kcache[base] = __float2bfloat16_rn(o);
        vcache[base] = __float2bfloat16_rn(dv[(size_t)r * 256 + kh * 128 + d]);
    }
}

// GQA-8x KV-Shared Online FlashAttention (16 Q / 2 KV x 128) over ring-buffer KV [nslot, kv_cap, 2, 128].
// 8 warps = all 8 Q heads of KV head kh share 16B coalesced K/V tiles in 8 KiB SMEM (8x less KV DRAM, 0% modulo!). grid (2, M) x 256
extern "C" __global__ void __launch_bounds__(256) df_attn(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, bf16* __restrict__ out) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[16][128];
    __shared__ __align__(16) bf16 sV[16][128];
    const int kh = blockIdx.x, r = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = kh * 8 + warp;
    const int end = rpos[r] + 1;
    const int k0 = end > DF_WIN ? end - DF_WIN : 0;
    const int n = end - k0;
    const bool pow2 = (kv_cap & (kv_cap - 1)) == 0;
    const int kmask = kv_cap - 1;
    const bf16* kc = kcache + (size_t)rslot[r] * kv_cap * 256;
    const bf16* vc = vcache + (size_t)rslot[r] * kv_cap * 256;
    const uint2 qv = *reinterpret_cast<const uint2*>(q + (size_t)r * DF_D + h * 128 + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x, q1 = q01.y, q2 = q23.x, q3 = q23.y;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m_run = -INFINITY, l_run = 0.f;
    const int lrow = tid >> 4, lcol8 = (tid & 15) * 8;
    for (int t0 = 0; t0 < n; t0 += 16) {
        const int tn = min(16, n - t0);
        if (lrow < tn) {
            const int pos = k0 + t0 + lrow;
            const int spos = pow2 ? (pos & kmask) : (pos % kv_cap);
            const size_t off = ((size_t)spos * 2 + kh) * 128 + lcol8;
            *reinterpret_cast<uint4*>(&sK[lrow][lcol8]) = *reinterpret_cast<const uint4*>(kc + off);
            *reinterpret_cast<uint4*>(&sV[lrow][lcol8]) = *reinterpret_cast<const uint4*>(vc + off);
        }
        __syncthreads();
        float sc[16];
        float mc = -INFINITY;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j < tn) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sK[j][lane * 4]);
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                float a = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
                a += __shfl_xor_sync(0xffffffffu, a, 16);
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                sc[j] = a * 0.08838834764831845f;
                mc = fmaxf(mc, sc[j]);
            }
        }
        const float mn = fmaxf(m_run, mc);
        const float al = (m_run > -1e30f) ? __expf(m_run - mn) : 0.f;
        o0 *= al; o1 *= al; o2 *= al; o3 *= al; l_run *= al;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j < tn) {
                const float p = __expf(sc[j] - mn);
                l_run += p;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sV[j][lane * 4]);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                o0 = fmaf(p, v01.x, o0); o1 = fmaf(p, v01.y, o1);
                o2 = fmaf(p, v23.x, o2); o3 = fmaf(p, v23.y, o3);
            }
        }
        m_run = mn;
        __syncthreads();
    }
    const float inv = 1.0f / l_run;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0 * inv, o1 * inv);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2 * inv, o3 * inv);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&b01);
    ov.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(out + (size_t)r * DF_D + h * 128 + lane * 4) = ov;
}

// 4-way Split-KV GQA-8x FlashDecoding for small M (M<=16): grid (2, M, 4) x 256 -> saturates all 48 SMs on long_qsa!
// Writes partial (m, l, o[128]) per (r, h, sp) to scratch [M, 16, 4, 130] f32.
extern "C" __global__ void __launch_bounds__(256) df_attn_sk(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, float* __restrict__ tmp) { PDL_ENTRY
    __shared__ __align__(16) bf16 sK[16][128];
    __shared__ __align__(16) bf16 sV[16][128];
    const int kh = blockIdx.x, r = blockIdx.y, sp = blockIdx.z, ns = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = kh * 8 + warp;
    const int end = rpos[r] + 1;
    const int k0 = end > DF_WIN ? end - DF_WIN : 0;
    const int ntot = end - k0;
    const int chunk = (ntot + ns - 1) / ns;
    const int s0 = sp * chunk;
    const int s1 = min(ntot, s0 + chunk);
    const int n = max(0, s1 - s0);
    float* dst = tmp + (((size_t)r * 16 + h) * ns + sp) * 130;
    if (n == 0) {
        if (lane == 0) { dst[0] = -INFINITY; dst[1] = 0.f; }
        return;
    }
    const bool pow2 = (kv_cap & (kv_cap - 1)) == 0;
    const int kmask = kv_cap - 1;
    const bf16* kc = kcache + (size_t)rslot[r] * kv_cap * 256;
    const bf16* vc = vcache + (size_t)rslot[r] * kv_cap * 256;
    const uint2 qv = *reinterpret_cast<const uint2*>(q + (size_t)r * DF_D + h * 128 + lane * 4);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
    const float q0 = q01.x, q1 = q01.y, q2 = q23.x, q3 = q23.y;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float m_run = -INFINITY, l_run = 0.f;
    const int lrow = tid >> 4, lcol8 = (tid & 15) * 8;
    for (int t0 = 0; t0 < n; t0 += 16) {
        const int tn = min(16, n - t0);
        if (lrow < tn) {
            const int pos = k0 + s0 + t0 + lrow;
            const int spos = pow2 ? (pos & kmask) : (pos % kv_cap);
            const size_t off = ((size_t)spos * 2 + kh) * 128 + lcol8;
            *reinterpret_cast<uint4*>(&sK[lrow][lcol8]) = *reinterpret_cast<const uint4*>(kc + off);
            *reinterpret_cast<uint4*>(&sV[lrow][lcol8]) = *reinterpret_cast<const uint4*>(vc + off);
        }
        __syncthreads();
        float sc[16];
        float mc = -INFINITY;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j < tn) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sK[j][lane * 4]);
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                float a = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
                a += __shfl_xor_sync(0xffffffffu, a, 16);
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                sc[j] = a * 0.08838834764831845f;
                mc = fmaxf(mc, sc[j]);
            }
        }
        const float mn = fmaxf(m_run, mc);
        const float al = (m_run > -1e30f) ? __expf(m_run - mn) : 0.f;
        o0 *= al; o1 *= al; o2 *= al; o3 *= al; l_run *= al;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            if (j < tn) {
                const float p = __expf(sc[j] - mn);
                l_run += p;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sV[j][lane * 4]);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                o0 = fmaf(p, v01.x, o0); o1 = fmaf(p, v01.y, o1);
                o2 = fmaf(p, v23.x, o2); o3 = fmaf(p, v23.y, o3);
            }
        }
        m_run = mn;
        __syncthreads();
    }
    if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
    dst[2 + lane * 4 + 0] = o0;
    dst[2 + lane * 4 + 1] = o1;
    dst[2 + lane * 4 + 2] = o2;
    dst[2 + lane * 4 + 3] = o3;
}
// Reduce 4 KV splits -> out [M, 16, 128] bf16. grid (16, M) x 128
extern "C" __global__ void __launch_bounds__(128) df_attn_sk_red(const float* __restrict__ tmp, int ns, bf16* __restrict__ out) { PDL_ENTRY
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float* base = tmp + ((size_t)r * 16 + h) * ns * 130;
    float mx = -INFINITY;
    for (int s = 0; s < ns; s++) mx = fmaxf(mx, base[s * 130]);
    float ls = 0.f, acc = 0.f;
    for (int s = 0; s < ns; s++) {
        const float ms = base[s * 130], l = base[s * 130 + 1];
        if (l > 0.f) {
            const float w = __expf(ms - mx);
            ls += l * w;
            acc = fmaf(base[s * 130 + 2 + d], w, acc);
        }
    }
    out[(size_t)r * DF_D + h * 128 + d] = __float2bfloat16_rn(acc / ls);
}

// Slot-Batched Chunked GQA-8x FlashAttention (chunk=6, ZERO register spills for any B<=12!):
// Non-split: grid (2, bs, (B+5)/6) x 256 -> loads KV once per 6-token chunk (5-6x less KV DRAM at C=8..64!).
// Split-KV:  grid (2, bs*((B+5)/6), ns) x 256 -> 8-way Split-KV + 5x less KV DRAM for bs=1..4 on long context!
template <int BMAX, bool SPLIT>
static __device__ __forceinline__ void df_attn_blk_impl(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B, bf16* __restrict__ out, float* __restrict__ tmp) {
    __shared__ __align__(16) bf16 sK[16][128];
    __shared__ __align__(16) bf16 sV[16][128];
    const int kh = blockIdx.x;
    const int nch = (B + BMAX - 1) / BMAX;
    const int b = SPLIT ? (blockIdx.y / nch) : blockIdx.y;
    const int ch = SPLIT ? (blockIdx.y % nch) : blockIdx.z;
    const int sp = SPLIT ? blockIdx.z : 0;
    const int ns = SPLIT ? gridDim.z : 1;
    const int bj0 = ch * BMAX;
    const int bcnt = min(BMAX, B - bj0);
    if (bcnt <= 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = kh * 8 + warp;
    const int r0 = b * B + bj0;
    const int pos0 = rpos[r0];
    const int slot = rslot[r0];
    const int end_max = pos0 + bcnt;
    const int k0 = (pos0 + 1 > DF_WIN) ? (pos0 + 1 - DF_WIN) : 0;
    const int ntot = end_max - k0;
    const int chunk = SPLIT ? ((ntot + ns - 1) / ns) : ntot;
    const int s0 = SPLIT ? (sp * chunk) : 0;
    const int s1 = SPLIT ? min(ntot, s0 + chunk) : ntot;
    const int n = max(0, s1 - s0);
    if (SPLIT && n == 0) {
        if (lane == 0) {
            for (int bj = 0; bj < bcnt; bj++) {
                float* dst = tmp + (((size_t)(r0 + bj) * 16 + h) * ns + sp) * 130;
                dst[0] = -INFINITY; dst[1] = 0.f;
            }
        }
        return;
    }
    const bool pow2 = (kv_cap & (kv_cap - 1)) == 0;
    const int kmask = kv_cap - 1;
    const bf16* kc = kcache + (size_t)slot * kv_cap * 256;
    const bf16* vc = vcache + (size_t)slot * kv_cap * 256;
    uint2 qv[BMAX];
    float o0[BMAX], o1[BMAX], o2[BMAX], o3[BMAX], mr[BMAX], lr[BMAX];
#pragma unroll
    for (int j = 0; j < BMAX; j++) {
        if (j < bcnt) qv[j] = *reinterpret_cast<const uint2*>(q + (size_t)(r0 + j) * DF_D + h * 128 + lane * 4);
        o0[j] = 0.f; o1[j] = 0.f; o2[j] = 0.f; o3[j] = 0.f; mr[j] = -INFINITY; lr[j] = 0.f;
    }
    const int lrow = tid >> 4, lcol8 = (tid & 15) * 8;
    for (int t0 = 0; t0 < n; t0 += 16) {
        const int tn = min(16, n - t0);
        if (lrow < tn) {
            const int pos = k0 + s0 + t0 + lrow;
            const int spos = pow2 ? (pos & kmask) : (pos % kv_cap);
            const size_t off = ((size_t)spos * 2 + kh) * 128 + lcol8;
            *reinterpret_cast<uint4*>(&sK[lrow][lcol8]) = *reinterpret_cast<const uint4*>(kc + off);
            *reinterpret_cast<uint4*>(&sV[lrow][lcol8]) = *reinterpret_cast<const uint4*>(vc + off);
        }
        __syncthreads();
#pragma unroll
        for (int bj = 0; bj < BMAX; bj++) {
            if (bj >= bcnt) break;
            const int p_hi = pos0 + bj;
            const int p_lo = (p_hi + 1 > DF_WIN) ? (p_hi + 1 - DF_WIN) : 0;
            const int tile_lo = k0 + s0 + t0;
            if (tile_lo > p_hi || tile_lo + tn - 1 < p_lo) continue;
            const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv[bj].x));
            const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv[bj].y));
            float sc[16];
            float mc = -INFINITY;
#pragma unroll
            for (int t = 0; t < 16; t++) {
                const int kp = tile_lo + t;
                if (t < tn && kp >= p_lo && kp <= p_hi) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(&sK[t][lane * 4]);
                    const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                    const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                    float a = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
                    a += __shfl_xor_sync(0xffffffffu, a, 16);
                    a += __shfl_xor_sync(0xffffffffu, a, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 4);
                    a += __shfl_xor_sync(0xffffffffu, a, 2);
                    a += __shfl_xor_sync(0xffffffffu, a, 1);
                    sc[t] = a * 0.08838834764831845f;
                    mc = fmaxf(mc, sc[t]);
                } else {
                    sc[t] = -INFINITY;
                }
            }
            const float mn = fmaxf(mr[bj], mc);
            const float al = (mr[bj] > -1e30f) ? __expf(mr[bj] - mn) : 0.f;
            o0[bj] *= al; o1[bj] *= al; o2[bj] *= al; o3[bj] *= al; lr[bj] *= al;
#pragma unroll
            for (int t = 0; t < 16; t++) {
                if (sc[t] > -1e30f) {
                    const float p = __expf(sc[t] - mn);
                    lr[bj] += p;
                    const uint2 vv = *reinterpret_cast<const uint2*>(&sV[t][lane * 4]);
                    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                    o0[bj] = fmaf(p, v01.x, o0[bj]); o1[bj] = fmaf(p, v01.y, o1[bj]);
                    o2[bj] = fmaf(p, v23.x, o2[bj]); o3[bj] = fmaf(p, v23.y, o3[bj]);
                }
            }
            mr[bj] = mn;
        }
        __syncthreads();
    }
#pragma unroll
    for (int bj = 0; bj < BMAX; bj++) {
        if (bj >= bcnt) break;
        if (SPLIT) {
            float* dst = tmp + (((size_t)(r0 + bj) * 16 + h) * ns + sp) * 130;
            if (lane == 0) { dst[0] = mr[bj]; dst[1] = lr[bj]; }
            dst[2 + lane * 4 + 0] = o0[bj]; dst[2 + lane * 4 + 1] = o1[bj];
            dst[2 + lane * 4 + 2] = o2[bj]; dst[2 + lane * 4 + 3] = o3[bj];
        } else {
            const float inv = 1.0f / lr[bj];
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0[bj] * inv, o1[bj] * inv);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2[bj] * inv, o3[bj] * inv);
            uint2 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&b01);
            ov.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(out + (size_t)(r0 + bj) * DF_D + h * 128 + lane * 4) = ov;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) df_attn_blk6(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B, bf16* __restrict__ out) { PDL_ENTRY
    df_attn_blk_impl<6, false>(q, kcache, vcache, rpos, rslot, kv_cap, B, out, nullptr);
}
extern "C" __global__ void __launch_bounds__(256) df_attn_blk6_sk(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B, float* __restrict__ tmp) { PDL_ENTRY
    df_attn_blk_impl<6, true>(q, kcache, vcache, rpos, rslot, kv_cap, B, nullptr, tmp);
}

// ============================================================================================================
// Tensor Core GQA-8x FlashAttention for DFlash2 (m16n8k16, Bc=32, BMAX=8, 4 warps = 128 threads, 16 KiB SMEM):
// Each warp owns 2 consecutive draft tokens x 8 Q heads = 16 full MMA rows (0 wasted half-tiles!).
// In-register softmax packs P directly from MMA C-layout -> MMA A-layout (ZERO sP SMEM, ZERO extra barriers!).
// cp.async overlaps sV with QK+softmax and next sK with PV; XOR-swizzled 16 KiB sK+sV -> 0 bank conflicts!
// ============================================================================================================
__device__ __forceinline__ void df_cp16(void* sdst, const void* gsrc, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ uint32_t df_pack_bf162(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool SPLIT>
static __device__ __forceinline__ void df_attn_tc_impl(
        const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B,
        bf16* __restrict__ out, float* __restrict__ tmp) {
    constexpr int BMAX = 8, BC = 32;
    __shared__ __align__(16) bf16 sK[BC * DF_HD];
    __shared__ __align__(16) bf16 sV[BC * DF_HD];
    const int kh = blockIdx.x;
    const int nch = (B + BMAX - 1) / BMAX;
    const int b = SPLIT ? (blockIdx.y / nch) : blockIdx.y;
    const int ch = SPLIT ? (blockIdx.y % nch) : blockIdx.z;
    const int sp = SPLIT ? blockIdx.z : 0;
    const int ns = SPLIT ? gridDim.z : 1;
    const int bj0 = ch * BMAX;
    const int bcnt = min(BMAX, B - bj0);
    if (bcnt <= 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int h = kh * 8 + g;
    const int t0_tok = 2 * warp, t1_tok = t0_tok + 1;
    const bool has0 = (t0_tok < bcnt), has1 = (t1_tok < bcnt);
    const int r0 = b * B + bj0;
    const int pos0 = rpos[r0];
    const int slot = rslot[r0];
    const int end_max = pos0 + bcnt;
    const int k0 = (pos0 + 1 > DF_WIN) ? (pos0 + 1 - DF_WIN) : 0;
    const int ntot = end_max - k0;
    const int chunk = SPLIT ? ((ntot + ns - 1) / ns) : ntot;
    const int s0 = SPLIT ? (sp * chunk) : 0;
    const int s1 = SPLIT ? min(ntot, s0 + chunk) : ntot;
    const int n = max(0, s1 - s0);
    if (SPLIT && n == 0) {
        if (t4 == 0) {
            if (has0) {
                float* d0 = tmp + (((size_t)(r0 + t0_tok) * 16 + h) * ns + sp) * 130;
                d0[0] = -INFINITY; d0[1] = 0.f;
            }
            if (has1) {
                float* d1 = tmp + (((size_t)(r0 + t1_tok) * 16 + h) * ns + sp) * 130;
                d1[0] = -INFINITY; d1[1] = 0.f;
            }
        }
        return;
    }
    const bool pow2 = (kv_cap & (kv_cap - 1)) == 0;
    const int kmask = kv_cap - 1;
    const bf16* kc = kcache + (size_t)slot * kv_cap * 256;
    const bf16* vc = vcache + (size_t)slot * kv_cap * 256;
    uint32_t qa[8][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + (size_t)(r0 + (has0 ? t0_tok : 0)) * DF_D + h * DF_HD);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + (size_t)(r0 + (has1 ? t1_tok : 0)) * DF_D + h * DF_HD);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            qa[ks][0] = has0 ? q0[ks * 8 + t4]     : 0u;
            qa[ks][1] = has1 ? q1[ks * 8 + t4]     : 0u;
            qa[ks][2] = has0 ? q0[ks * 8 + 4 + t4] : 0u;
            qa[ks][3] = has1 ? q1[ks * 8 + 4 + t4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) { o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f; }
    float m_run0 = -INFINITY, l_run0 = 0.f;
    float m_run1 = -INFINITY, l_run1 = 0.f;
    const int p_hi0 = pos0 + t0_tok, p_lo0 = (p_hi0 + 1 > DF_WIN) ? (p_hi0 + 1 - DF_WIN) : 0;
    const int p_hi1 = pos0 + t1_tok, p_lo1 = (p_hi1 + 1 > DF_WIN) ? (p_hi1 + 1 - DF_WIN) : 0;
    auto load_tile = [&](bf16* smem, const bf16* gbase, int c0) {
        const int cn = min(BC, n - c0);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + j * 128;
            const int kk = i >> 4, pc = i & 15;
            const bool v = kk < cn;
            const int pos = k0 + s0 + c0 + kk;
            const int spos = pow2 ? (pos & kmask) : (pos % kv_cap);
            const size_t off = ((size_t)spos * 2 + kh) * DF_HD + pc * 8;
            df_cp16(smem + (kk * 16 + (pc ^ (kk & 7))) * 8, gbase + (v ? off : 0), v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (n > 0) load_tile(sK, kc, 0);
    for (int c0 = 0; c0 < n; c0 += BC) {
        const int cn = min(BC, n - c0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_tile(sV, vc, c0);
        // QK^T: 4 tiles of n=8 (Bc=32) x 8 steps of k=16 (HD=128)
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            float c0_ = 0.f, c1_ = 0.f, c2_ = 0.f, c3_ = 0.f;
            const int krow = nt * 8 + (lane & 7);
            const int kswz = krow & 7;
            const int khalf = (lane >> 3) & 1;
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                const int pc = ks * 2 + khalf;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sK + (krow * 16 + (pc ^ kswz)) * 8);
                uint32_t kb0, kb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(kb0), "=r"(kb1) : "r"(addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(c0_), "+f"(c1_), "+f"(c2_), "+f"(c3_)
                             : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(kb0), "r"(kb1));
            }
            const int kp0 = k0 + s0 + c0 + nt * 8 + 2 * t4;
            const int kp1 = kp0 + 1;
            const bool v0 = (nt * 8 + 2 * t4) < cn;
            const bool v1 = (nt * 8 + 2 * t4 + 1) < cn;
            sc[nt][0] = (has0 && v0 && kp0 >= p_lo0 && kp0 <= p_hi0) ? (c0_ * 0.08838834764831845f) : -INFINITY;
            sc[nt][1] = (has0 && v1 && kp1 >= p_lo0 && kp1 <= p_hi0) ? (c1_ * 0.08838834764831845f) : -INFINITY;
            sc[nt][2] = (has1 && v0 && kp0 >= p_lo1 && kp0 <= p_hi1) ? (c2_ * 0.08838834764831845f) : -INFINITY;
            sc[nt][3] = (has1 && v1 && kp1 >= p_lo1 && kp1 <= p_hi1) ? (c3_ * 0.08838834764831845f) : -INFINITY;
        }
        // In-register online softmax (ZERO SMEM, ZERO barriers!) -> pack directly into MMA A-fragments pa[2][4]
        float mc0 = -INFINITY, mc1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            mc0 = fmaxf(mc0, fmaxf(sc[nt][0], sc[nt][1]));
            mc1 = fmaxf(mc1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, 1));
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffffu, mc0, 2));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, 1));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffffu, mc1, 2));
        const bool act0 = (mc0 > -1e30f), act1 = (mc1 > -1e30f);
        const float mn0 = act0 ? fmaxf(m_run0, mc0) : m_run0;
        const float mn1 = act1 ? fmaxf(m_run1, mc1) : m_run1;
        const float al0 = act0 ? ((m_run0 > -1e30f) ? __expf(m_run0 - mn0) : 0.f) : 1.f;
        const float al1 = act1 ? ((m_run1 > -1e30f) ? __expf(m_run1 - mn1) : 0.f) : 1.f;
        l_run0 *= al0; l_run1 *= al1;
        m_run0 = mn0;  m_run1 = mn1;
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            o[nt][0] *= al0; o[nt][1] *= al0;
            o[nt][2] *= al1; o[nt][3] *= al1;
        }
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pa[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int n0 = 2 * ks, n1 = n0 + 1;
            const float p00 = (act0 && sc[n0][0] > -1e30f) ? __expf(sc[n0][0] - mn0) : 0.f;
            const float p01 = (act0 && sc[n0][1] > -1e30f) ? __expf(sc[n0][1] - mn0) : 0.f;
            const float p02 = (act0 && sc[n1][0] > -1e30f) ? __expf(sc[n1][0] - mn0) : 0.f;
            const float p03 = (act0 && sc[n1][1] > -1e30f) ? __expf(sc[n1][1] - mn0) : 0.f;
            const float p10 = (act1 && sc[n0][2] > -1e30f) ? __expf(sc[n0][2] - mn1) : 0.f;
            const float p11 = (act1 && sc[n0][3] > -1e30f) ? __expf(sc[n0][3] - mn1) : 0.f;
            const float p12 = (act1 && sc[n1][2] > -1e30f) ? __expf(sc[n1][2] - mn1) : 0.f;
            const float p13 = (act1 && sc[n1][3] > -1e30f) ? __expf(sc[n1][3] - mn1) : 0.f;
            ps0 += (p00 + p01) + (p02 + p03);
            ps1 += (p10 + p11) + (p12 + p13);
            pa[ks][0] = df_pack_bf162(p00, p01);
            pa[ks][1] = df_pack_bf162(p10, p11);
            pa[ks][2] = df_pack_bf162(p02, p03);
            pa[ks][3] = df_pack_bf162(p12, p13);
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l_run0 += ps0;
        l_run1 += ps1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c0 + BC < n) load_tile(sK, kc, c0 + BC);
        if (act0 || act1) {
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const int vrow = ks * 16 + (lane & 15);
                const int vswz = vrow & 7;
#pragma unroll
                for (int nt = 0; nt < 16; nt++) {
                    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(sV + (vrow * 16 + (nt ^ vswz)) * 8);
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                                 : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1));
                }
            }
        }
    }
    if (SPLIT) {
        if (has0) {
            float* d0 = tmp + (((size_t)(r0 + t0_tok) * 16 + h) * ns + sp) * 130;
            if (t4 == 0) { d0[0] = m_run0; d0[1] = l_run0; }
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                d0[2 + nt * 8 + 2 * t4]     = o[nt][0];
                d0[2 + nt * 8 + 2 * t4 + 1] = o[nt][1];
            }
        }
        if (has1) {
            float* d1 = tmp + (((size_t)(r0 + t1_tok) * 16 + h) * ns + sp) * 130;
            if (t4 == 0) { d1[0] = m_run1; d1[1] = l_run1; }
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                d1[2 + nt * 8 + 2 * t4]     = o[nt][2];
                d1[2 + nt * 8 + 2 * t4 + 1] = o[nt][3];
            }
        }
    } else {
        if (has0) {
            const float inv0 = 1.0f / l_run0;
            uint32_t* o0 = reinterpret_cast<uint32_t*>(out + (size_t)(r0 + t0_tok) * DF_D + h * DF_HD);
#pragma unroll
            for (int nt = 0; nt < 16; nt++) o0[nt * 4 + t4] = df_pack_bf162(o[nt][0] * inv0, o[nt][1] * inv0);
        }
        if (has1) {
            const float inv1 = 1.0f / l_run1;
            uint32_t* o1 = reinterpret_cast<uint32_t*>(out + (size_t)(r0 + t1_tok) * DF_D + h * DF_HD);
#pragma unroll
            for (int nt = 0; nt < 16; nt++) o1[nt * 4 + t4] = df_pack_bf162(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
}
extern "C" __global__ void __launch_bounds__(128, 3) df_attn_tc(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B, bf16* __restrict__ out) { PDL_ENTRY
    df_attn_tc_impl<false>(q, kcache, vcache, rpos, rslot, kv_cap, B, out, nullptr);
}
extern "C" __global__ void __launch_bounds__(128, 3) df_attn_tc_sk(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, int B, float* __restrict__ tmp) { PDL_ENTRY
    df_attn_tc_impl<true>(q, kcache, vcache, rpos, rslot, kv_cap, B, nullptr, tmp);
}

// Draft MLP SwiGLU: gate [M, 6144] f32, up [M, 6144] f32 -> act [M, 6144] bf16. grid (24, M) x 256
extern "C" __global__ void df_swiglu(const float* __restrict__ g, const float* __restrict__ u, bf16* __restrict__ act) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i >= DF_I) return;
    const float gv = bfr(g[(size_t)r * DF_I + i]);
    const float uv = bfr(u[(size_t)r * DF_I + i]);
    act[(size_t)r * DF_I + i] = __float2bfloat16_rn(bfr(gv / (1.0f + expf(-gv))) * uv);
}

// Extract slots 1..B-1 from x [bs*B, 2048] -> pred_h [bs*(B-1), 2048]. grid (8, bs*(B-1)) x 256
extern "C" __global__ void df_gather_pred(const bf16* __restrict__ x, int B, bf16* __restrict__ pred_h) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, idx = blockIdx.y;
    if (d >= DF_D) return;
    const int np = B - 1;
    const int b = idx / np, e = idx % np;
    const int src_r = b * B + 1 + e;
    pred_h[(size_t)idx * DF_D + d] = x[(size_t)src_r * DF_D + d];
}

// Fast 2-stage parallel exact top-16 per row of logits [N, V] f32:
// Stage 1: grid (32, N) x 256 -> vectorized float4 scan + warp-shuffle 8-warp merge (8x fewer barriers!).
#define DF_TOPK_CH 32
extern "C" __global__ void __launch_bounds__(256) df_topk16_p1(const float* __restrict__ logits, int V, int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) { PDL_ENTRY
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int chunk = (V + DF_TOPK_CH - 1) / DF_TOPK_CH;
    const int i0 = ch * chunk, i1 = min(V, i0 + chunk);
    const float* lg = logits + (size_t)r * V;
    float tv[DF_TOPK];
    int ti[DF_TOPK];
#pragma unroll
    for (int k = 0; k < DF_TOPK; k++) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    float worst = -INFINITY;
    auto push = [&](float v, int idx) {
        if (v > worst) {
            int pos = DF_TOPK - 1;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && idx < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--;
            }
            tv[pos] = v; ti[pos] = idx;
            worst = tv[DF_TOPK - 1];
        }
    };
    const int i0_4 = (i0 + 3) & ~3, i1_4 = i1 & ~3;
    for (int i = i0 + tid; i < min(i0_4, i1); i += 256) push(bfr(lg[i]), i);
    for (int i = i0_4 + tid * 4; i < i1_4; i += 256 * 4) {
        const float4 f = *reinterpret_cast<const float4*>(lg + i);
        push(bfr(f.x), i); push(bfr(f.y), i + 1); push(bfr(f.z), i + 2); push(bfr(f.w), i + 3);
    }
    for (int i = max(i1_4, i0) + tid; i < i1; i += 256) push(bfr(lg[i]), i);
    __shared__ float wv[8];
    __shared__ int wi[8], wwho[8], best_who;
    int ptr = 0;
    const size_t ob = ((size_t)r * DF_TOPK_CH + ch) * DF_TOPK;
    for (int out_k = 0; out_k < DF_TOPK; out_k++) {
        float cv = ptr < DF_TOPK ? tv[ptr] : -INFINITY;
        int ci = ptr < DF_TOPK ? ti[ptr] : 0x7fffffff;
        int cw = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            const int ow = __shfl_xor_sync(0xffffffffu, cw, off);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; cw = ow; }
        }
        if (lane == 0) { wv[warp] = cv; wi[warp] = ci; wwho[warp] = cw; }
        __syncthreads();
        if (warp == 0) {
            float bv = lane < 8 ? wv[lane] : -INFINITY;
            int bi = lane < 8 ? wi[lane] : 0x7fffffff;
            int bw = lane < 8 ? wwho[lane] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            if (lane == 0) { tmp_vals[ob + out_k] = bv; tmp_ids[ob + out_k] = bi; best_who = bw; }
        }
        __syncthreads();
    if (tid == best_who) ptr++;
    }
}
// BF16 vectorized uint4 (8 elements/load) Stage-1 ZERO-SPILL top-16 (register-only top-4/thread, 0 local-memory spills -> 40x faster at C=64!).
extern "C" __global__ void __launch_bounds__(256) df_topk16_p1_bf16(const bf16* __restrict__ logits, int V, int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) { PDL_ENTRY
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int chunk = (V + DF_TOPK_CH - 1) / DF_TOPK_CH;
    const int i0 = ch * chunk, i1 = min(V, i0 + chunk);
    const bf16* lg = logits + (size_t)r * V;
    float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY, t3 = -INFINITY;
    int k0 = 0x7fffffff, k1 = 0x7fffffff, k2 = 0x7fffffff, k3 = 0x7fffffff;
    auto push = [&](float v, int idx) {
        if (v > t3 || (v == t3 && idx < k3)) {
            if (v > t1 || (v == t1 && idx < k1)) {
                t3 = t2; k3 = k2; t2 = t1; k2 = k1;
                if (v > t0 || (v == t0 && idx < k0)) { t1 = t0; k1 = k0; t0 = v; k0 = idx; }
                else { t1 = v; k1 = idx; }
            } else {
                if (v > t2 || (v == t2 && idx < k2)) { t3 = t2; k3 = k2; t2 = v; k2 = idx; }
                else { t3 = v; k3 = idx; }
            }
        }
    };
    const int i0_8 = (i0 + 7) & ~7, i1_8 = i1 & ~7;
    for (int i = i0 + tid; i < min(i0_8, i1); i += 256) push(__bfloat162float(lg[i]), i);
    for (int i = i0_8 + tid * 8; i < i1_8; i += 256 * 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(lg + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        push(f0.x, i); push(f0.y, i + 1); push(f1.x, i + 2); push(f1.y, i + 3);
        push(f2.x, i + 4); push(f2.y, i + 5); push(f3.x, i + 6); push(f3.y, i + 7);
    }
    for (int i = max(i1_8, i0) + tid; i < i1; i += 256) push(__bfloat162float(lg[i]), i);
    __shared__ float wv[8];
    __shared__ int wi[8], wwho[8], best_who;
    const size_t ob = ((size_t)r * DF_TOPK_CH + ch) * DF_TOPK;
    for (int out_k = 0; out_k < DF_TOPK; out_k++) {
        float cv = t0;
        int ci = k0;
        int cw = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            const int ow = __shfl_xor_sync(0xffffffffu, cw, off);
            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; cw = ow; }
        }
        if (lane == 0) { wv[warp] = cv; wi[warp] = ci; wwho[warp] = cw; }
        __syncthreads();
        if (warp == 0) {
            float bv = lane < 8 ? wv[lane] : -INFINITY;
            int bi = lane < 8 ? wi[lane] : 0x7fffffff;
            int bw = lane < 8 ? wwho[lane] : 0;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            if (lane == 0) { tmp_vals[ob + out_k] = bv; tmp_ids[ob + out_k] = bi; best_who = bw; }
        }
        __syncthreads();
        if (tid == best_who) {
            t0 = t1; k0 = k1; t1 = t2; k1 = k2; t2 = t3; k2 = k3; t3 = -INFINITY; k3 = 0x7fffffff;
        }
    }
}
// Stage 2: grid N x 256 -> merges 32*16 = 512 candidates into exact final top-16
extern "C" __global__ void __launch_bounds__(256) df_topk16_p2(const int* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int* __restrict__ cand_ids, float* __restrict__ cand_vals, const int* __restrict__ sub_ids) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const int* si_g = tmp_ids + (size_t)r * (DF_TOPK_CH * DF_TOPK);
    const float* sv_g = tmp_vals + (size_t)r * (DF_TOPK_CH * DF_TOPK);
    float v0 = sv_g[tid], v1 = sv_g[tid + 256];
    int i0 = si_g[tid], i1 = si_g[tid + 256];
    if (v1 > v0 || (v1 == v0 && i1 < i0)) { float tv = v0; v0 = v1; v1 = tv; int ti = i0; i0 = i1; i1 = ti; }
    int ptr = 0;
    __shared__ float rv[256];
    __shared__ int ri[256], rwho[256];
    for (int out_k = 0; out_k < DF_TOPK; out_k++) {
        rv[tid] = ptr == 0 ? v0 : (ptr == 1 ? v1 : -INFINITY);
        ri[tid] = ptr == 0 ? i0 : (ptr == 1 ? i1 : 0x7fffffff);
        rwho[tid] = tid;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (rv[tid + s] > rv[tid] || (rv[tid + s] == rv[tid] && ri[tid + s] < ri[tid])) {
                    rv[tid] = rv[tid + s]; ri[tid] = ri[tid + s]; rwho[tid] = rwho[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) { cand_vals[r * DF_TOPK + out_k] = rv[0]; cand_ids[r * DF_TOPK + out_k] = sub_ids ? sub_ids[ri[0]] : ri[0]; }
        if (tid == rwho[0]) ptr++;
        __syncthreads();
    }
}

// Exact top-16 per row of logits [N, V] f32 -> cand_ids [N, 16] i32, cand_vals [N, 16] f32. grid N x 256
extern "C" __global__ void __launch_bounds__(256) df_topk16(const float* __restrict__ logits, int V, int* __restrict__ cand_ids, float* __restrict__ cand_vals) { PDL_ENTRY
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)r * V;
    float tv[DF_TOPK];
    int ti[DF_TOPK];
#pragma unroll
    for (int k = 0; k < DF_TOPK; k++) { tv[k] = -INFINITY; ti[k] = 0; }
    float worst = -INFINITY;
    for (int i = tid; i < V; i += 256) {
        const float v = bfr(lg[i]);
        if (v > worst) {
            int pos = DF_TOPK - 1;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--;
            }
            tv[pos] = v; ti[pos] = i;
            worst = tv[DF_TOPK - 1];
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    int ptr = 0;
    for (int out_k = 0; out_k < DF_TOPK; out_k++) {
        sv[tid] = ptr < DF_TOPK ? tv[ptr] : -INFINITY;
        si[tid] = ptr < DF_TOPK ? ti[ptr] : 0x7fffffff;
        __syncthreads();
        // Parallel tree max over 256 entries
        __shared__ float rv[256];
        __shared__ int ri[256];
        __shared__ int rwho[256];
        rv[tid] = sv[tid]; ri[tid] = si[tid]; rwho[tid] = tid;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (rv[tid + s] > rv[tid] || (rv[tid + s] == rv[tid] && ri[tid + s] < ri[tid])) {
                    rv[tid] = rv[tid + s]; ri[tid] = ri[tid + s]; rwho[tid] = rwho[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            cand_vals[r * DF_TOPK + out_k] = rv[0];
            cand_ids[r * DF_TOPK + out_k] = ri[0];
        }
        if (tid == rwho[0]) ptr++;
        __syncthreads();
    }
}

// DFlash2 CandidateSelector sequential path walk (100% mathematically identical to build_lattice + sample_path!).
// grid bs x 256 (one thread per rank dim d = 0..255).
// out_toks [bs, npred] i32, out_q [bs, npred, 16] f32.
extern "C" __global__ void __launch_bounds__(256) df_selector_walk(
        const int* __restrict__ anchors,
        const int* __restrict__ cand_ids,
        const float* __restrict__ unary,
        const float* __restrict__ proj_h,
        const bf16* __restrict__ pred_cb,
        const bf16* __restrict__ succ_cb,
        const float* __restrict__ temps,
        const int* __restrict__ greedy_mask,
        const float* __restrict__ uniforms,
        const float* __restrict__ topps,
        int npred,
        int* __restrict__ out_toks,
        float* __restrict__ out_q) { PDL_ENTRY
    const int b = blockIdx.x, d = threadIdx.x, warp = d >> 5, lane = d & 31;
    __shared__ int prev_tok;
    __shared__ float sc[DF_TOPK];
    __shared__ __align__(16) float s_ah[DF_RANK];
    if (d == 0) prev_tok = anchors[b];
    __syncthreads();
    for (int e = 0; e < npred; e++) {
        const int row = b * npred + e;
        s_ah[d] = ld(pred_cb + (size_t)prev_tok * DF_RANK + d) * proj_h[(size_t)row * DF_RANK + d];
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int c = warp + pass * 8;
            const int cid = cand_ids[row * DF_TOPK + c];
            const uint4 u = *reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * DF_RANK + lane * 8);
            const float4 a0 = *reinterpret_cast<const float4*>(s_ah + lane * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(s_ah + lane * 8 + 4);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            float dot = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, a0.w * f1.y)))
                      + fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, a1.w * f3.y)));
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) sc[c] = unary[row * DF_TOPK + c] + dot;
        }
        __syncthreads();
        if (d == 0) {
            int chosen = 0;
            if (greedy_mask[b]) {
                float best = sc[0];
                for (int c = 1; c < DF_TOPK; c++) if (sc[c] > best) { best = sc[c]; chosen = c; }
                float z = 0.f;
                for (int c = 0; c < DF_TOPK; c++) z += expf(sc[c] - best);
                out_q[row * DF_TOPK + 0] = 1.0f / z; // confidence prob of top-1 for adaptive survival truncation
                for (int c = 1; c < DF_TOPK; c++) out_q[row * DF_TOPK + c] = 0.0f;
            } else {
                const float inv_t = 1.0f / fmaxf(temps[b], 1e-5f);
                float mx = sc[0];
                for (int c = 1; c < DF_TOPK; c++) mx = fmaxf(mx, sc[c]);
                float z = 0.f;
                float p[DF_TOPK];
                for (int c = 0; c < DF_TOPK; c++) { p[c] = expf((sc[c] - mx) * inv_t); z += p[c]; }
                for (int c = 0; c < DF_TOPK; c++) p[c] /= z;
                // Nucleus-truncate the draft distribution q (any q is valid for exact rejection sampling; the host verifies
                // against the q written to out_q). Tail tokens the target's own top-p filter would zero are always rejected.
                const float tp = topps[b];
                if (tp < 1.f) {
                    unsigned keep = 0u; float cm = 0.f;
                    for (int it = 0; it < DF_TOPK && cm < tp; it++) {
                        int bi = -1; float bv = -1.f;
                        for (int c = 0; c < DF_TOPK; c++) if (!((keep >> c) & 1u) && p[c] > bv) { bv = p[c]; bi = c; }
                        keep |= 1u << bi; cm += bv;
                    }
                    for (int c = 0; c < DF_TOPK; c++) p[c] = ((keep >> c) & 1u) ? p[c] / cm : 0.f;
                }
                const float u = uniforms[row];
                float cum = 0.f;
                chosen = -1;
                int last_nz = 0;
                for (int c = 0; c < DF_TOPK; c++) {
                    out_q[row * DF_TOPK + c] = p[c];
                    cum += p[c];
                    if (p[c] > 0.f) last_nz = c;
                    if (u < cum && chosen < 0 && p[c] > 0.f) chosen = c;
                }
                if (chosen < 0) chosen = last_nz;
            }
            const int tok = cand_ids[row * DF_TOPK + chosen];
            out_toks[row] = tok;
            prev_tok = tok;
        }
        __syncthreads();
    }
}

// DDTree Best-First Conditional Draft Tree builder over DFlash2's CandidateSelector lattice (2026-12-12).
// Expands up to tree_b <= 16 nodes best-first by cumulative conditional log-prob using pred_cb/proj_h/succ_cb!
// Node 0 = anchor (par=-1, dep=0, msk=1). Every node u in 1..tree_b-1 has 0 <= par[u] < u, dep[u] in 1..npred.
// grid bs x 256. Outputs per batch item: out_tok[tree_b], out_par[tree_b], out_dep[tree_b], out_msk[tree_b], out_q[tree_b].
extern "C" __global__ void __launch_bounds__(256) df_selector_tree(
        const int* __restrict__ anchors,
        const int* __restrict__ cand_ids,
        const float* __restrict__ unary,
        const float* __restrict__ proj_h,
        const bf16* __restrict__ pred_cb,
        const bf16* __restrict__ succ_cb,
        const float* __restrict__ temps,
        const int* __restrict__ greedy_mask,
        int npred,
        int tree_b,
        int* __restrict__ out_tok,
        int* __restrict__ out_par,
        int* __restrict__ out_dep,
        uint32_t* __restrict__ out_msk,
        float* __restrict__ out_q) { PDL_ENTRY
    const int b = blockIdx.x, d = threadIdx.x, warp = d >> 5, lane = d & 31;
    constexpr int MAXB = 16;
    constexpr int MAXF = 64;
    __shared__ int t_tok[MAXB], t_par[MAXB], t_dep[MAXB];
    __shared__ uint32_t t_msk[MAXB];
    __shared__ float t_q[MAXB], t_logp[MAXB];
    __shared__ int f_par[MAXF], f_dep[MAXF], f_tok[MAXF], nf;
    __shared__ float f_logp[MAXF], f_q[MAXF];
    __shared__ float sc[DF_TOPK];
    __shared__ __align__(16) float s_ah[DF_RANK];
    __shared__ int exp_node, exp_tok, exp_e;
    __shared__ float exp_lp;
    if (d == 0) {
        t_tok[0] = anchors[b]; t_par[0] = -1; t_dep[0] = 0; t_msk[0] = 1u; t_q[0] = 1.0f; t_logp[0] = 0.0f;
        nf = 0;
        exp_node = 0; exp_tok = t_tok[0]; exp_e = 0; exp_lp = 0.0f;
    }
    __syncthreads();
    const int nb = tree_b < MAXB ? tree_b : MAXB;
    for (int step = 0; step < nb; step++) {
        // Expand exp_node at depth exp_e (if exp_e < npred and we still need more nodes)
        if (exp_node >= 0 && exp_e < npred && step + 1 < nb) {
            const int row = b * npred + exp_e;
            s_ah[d] = ld(pred_cb + (size_t)exp_tok * DF_RANK + d) * proj_h[(size_t)row * DF_RANK + d];
            __syncthreads();
#pragma unroll
            for (int pass = 0; pass < 2; pass++) {
                const int c = warp + pass * 8;
                const int cid = cand_ids[row * DF_TOPK + c];
                const uint4 u = *reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * DF_RANK + lane * 8);
                const float4 a0 = *reinterpret_cast<const float4*>(s_ah + lane * 8);
                const float4 a1 = *reinterpret_cast<const float4*>(s_ah + lane * 8 + 4);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                float dot = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y, fmaf(a0.z, f1.x, a0.w * f1.y)))
                          + fmaf(a1.x, f2.x, fmaf(a1.y, f2.y, fmaf(a1.z, f3.x, a1.w * f3.y)));
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                if (lane == 0) sc[c] = unary[row * DF_TOPK + c] + dot;
            }
            __syncthreads();
            if (d == 0) {
                // Parallel-masked DFlash2 logits are softer than autoregressive target logits at T>0 (especially with top_k/top_p);
                // calibrate temperature and mildly compensate top-1 continuation depth decay so shallow branches don't chop off depths 6..9.
                const int gm = greedy_mask[b];
                const float inv_t = (gm > 1) ? 1.0f : (gm ? 1.45f : (1.35f / fmaxf(temps[b], 0.55f)));
                float mx = sc[0];
                for (int c = 1; c < DF_TOPK; c++) mx = fmaxf(mx, sc[c]);
                float z = 0.f, p[DF_TOPK];
                for (int c = 0; c < DF_TOPK; c++) { p[c] = expf((sc[c] - mx) * inv_t); z += p[c]; }
                for (int c = 0; c < DF_TOPK; c++) p[c] /= z;
                // Push top candidates from this parent into the frontier
                const int max_ch = (exp_e == 0) ? 4 : (exp_e <= 2 ? 3 : 2);
                unsigned used = 0u;
                const float min_br = (gm > 1) ? 0.06f : (gm ? 0.12f : 0.08f);
                for (int k = 0; k < max_ch; k++) {
                    int bc = -1; float bp = -1.f;
                    for (int c = 0; c < DF_TOPK; c++) {
                        if (((used >> c) & 1u) == 0u && p[c] > bp) { bp = p[c]; bc = c; }
                    }
                    if (bc < 0) break;
                    used |= 1u << bc;
                    if (k > 1 && bp < min_br) break;
                    const float step_w = (gm > 1) ? 1.0f : ((k == 0 && exp_e >= 1) ? 0.72f : 1.0f);
                    const float lp = exp_lp + step_w * logf(fmaxf(bp, 1e-6f)) - (k > 0 && bp < min_br ? 20.0f : 0.0f);
                    if (nf < MAXF) {
                        f_par[nf] = exp_node; f_dep[nf] = exp_e + 1; f_tok[nf] = cand_ids[row * DF_TOPK + bc];
                        f_logp[nf] = lp; f_q[nf] = bp;
                        nf++;
                    }
                }
            }
            __syncthreads();
        }
        if (step + 1 >= nb) break;
        // Pop highest-cumulative-prob node from frontier as node u = step + 1
        if (d == 0) {
            int best = -1; float blp = -1e30f;
            for (int i = 0; i < nf; i++) {
                if (f_logp[i] > blp) { blp = f_logp[i]; best = i; }
            }
            const int u = step + 1;
            if (best >= 0) {
                const int pr = f_par[best];
                t_tok[u] = f_tok[best]; t_par[u] = pr; t_dep[u] = f_dep[best];
                t_msk[u] = t_msk[pr] | (1u << u); t_q[u] = f_q[best]; t_logp[u] = blp;
                // Remove best from frontier (swap with last)
                nf--;
                if (best < nf) {
                    f_par[best] = f_par[nf]; f_dep[best] = f_dep[nf]; f_tok[best] = f_tok[nf];
                    f_logp[best] = f_logp[nf]; f_q[best] = f_q[nf];
                }
                exp_node = u; exp_tok = t_tok[u]; exp_e = t_dep[u]; exp_lp = blp;
            } else {
                // Degenerate fallback: extend root
                t_tok[u] = cand_ids[(b * npred) * DF_TOPK]; t_par[u] = 0; t_dep[u] = 1;
                t_msk[u] = 1u | (1u << u); t_q[u] = 0.0f; t_logp[u] = -1e20f;
                exp_node = -1; exp_e = npred;
            }
        }
        __syncthreads();
    }
    if (d < nb) {
        const int o = b * nb + d;
        out_tok[o] = t_tok[d]; out_par[o] = t_par[d]; out_dep[o] = t_dep[d];
        out_msk[o] = t_msk[d]; out_q[o] = expf(fmaxf(t_logp[d], -20.0f));
    }
}

// ============================================================================================================
// 2-Pass Confidence-Guided Diffusion Refinement (DF_REFINE, 2026-12-12):
// Finds the longest high-confidence prefix t_1..t_k (conditional prob >= tau) from Pass 1, unmasks them in the
// draft block [anchor, t_1..t_k, MASK..MASK], and snapshots Pass 1's (cand_ids, cand_vals, sel_h). grid (bs) x 128
// ============================================================================================================
extern "C" __global__ void __launch_bounds__(128) df_refine_prep(
        const int* __restrict__ anchors, const int* __restrict__ cand_ids, const float* __restrict__ cand_vals,
        const float* __restrict__ sel_h, const bf16* __restrict__ pred_cb, const bf16* __restrict__ succ_cb,
        const float* __restrict__ temps, const int* __restrict__ greedy_mask, int npred, int mask_id, float tau, int max_unmask,
        int* __restrict__ ref_toks, int* __restrict__ ref_k,
        int* __restrict__ p1_ids, float* __restrict__ p1_vals, float* __restrict__ p1_sel) { PDL_ENTRY
    const int b = blockIdx.x, d = threadIdx.x, B = npred + 1;
    // Snapshot Pass 1 outputs for positions 0..npred-1
    for (int e = 0; e < npred; e++) {
        const int row = b * npred + e;
        if (d < DF_TOPK) {
            p1_ids[row * DF_TOPK + d] = cand_ids[row * DF_TOPK + d];
            p1_vals[row * DF_TOPK + d] = cand_vals[row * DF_TOPK + d];
        }
        p1_sel[row * DF_RANK + d] = sel_h[row * DF_RANK + d];
    }
    __shared__ float s_pred[DF_RANK];
    __shared__ float s_dot[DF_TOPK];
    __shared__ int s_cur, s_stop, s_k;
    if (d == 0) {
        s_cur = anchors[b];
        s_stop = 0;
        s_k = 0;
        ref_toks[b * B + 0] = anchors[b];
    }
    __syncthreads();
    const float inv_t = greedy_mask[b] ? 1.0f : (1.0f / fmaxf(temps[b], 1e-4f));
    const int lim = min(max_unmask, npred - 1);
    for (int e = 0; e < npred; e++) {
        if (e < lim && !s_stop) {
            const int row = b * npred + e;
            s_pred[d] = ld(pred_cb + (size_t)s_cur * DF_RANK + d) + sel_h[(size_t)row * DF_RANK + d];
            __syncthreads();
            for (int c = 0; c < DF_TOPK; c++) {
                const int cid = cand_ids[row * DF_TOPK + c];
                float v = s_pred[d] * ld(succ_cb + (size_t)cid * DF_RANK + d);
                v = df_block_sum(v);
                if (d == 0) s_dot[c] = v * 0.08838834764831845f;
                __syncthreads();
            }
            if (d == 0) {
                float mx = -1e30f;
                float sc[DF_TOPK];
                int best_c = 0;
                for (int c = 0; c < DF_TOPK; c++) {
                    sc[c] = (cand_vals[row * DF_TOPK + c] + s_dot[c]) * inv_t;
                    if (sc[c] > mx) { mx = sc[c]; best_c = c; }
                }
                float sum = 0.f;
                for (int c = 0; c < DF_TOPK; c++) sum += expf(sc[c] - mx);
                const float pbest = 1.0f / sum;
                if (pbest >= tau) {
                    const int tok = cand_ids[row * DF_TOPK + best_c];
                    ref_toks[b * B + e + 1] = tok;
                    s_cur = tok;
                    s_k = e + 1;
                } else {
                    ref_toks[b * B + e + 1] = mask_id;
                    s_stop = 1;
                }
            }
            __syncthreads();
        } else {
            if (d == 0) ref_toks[b * B + e + 1] = mask_id;
            __syncthreads();
        }
    }
    if (d == 0) ref_k[b] = s_k;
}

// Embed arbitrary token array [bs*B] -> [bs*B, 2048] bf16. grid (8, bs*B) x 256
extern "C" __global__ void df_embed_tokens(const bf16* __restrict__ E, const int* __restrict__ toks, bf16* __restrict__ out) { PDL_ENTRY
    const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= DF_D) return;
    out[(size_t)r * DF_D + d] = E[(size_t)toks[r] * DF_D + d];
}

// Merge Pass 1 (positions < ref_k[b]) and Pass 2 (positions >= ref_k[b]) predictions. grid (bs*npred) x 128
extern "C" __global__ void __launch_bounds__(128) df_refine_merge(
        const int* __restrict__ ref_k, int npred,
        const int* __restrict__ p1_ids, const float* __restrict__ p1_vals, const float* __restrict__ p1_sel,
        int* __restrict__ cand_ids, float* __restrict__ cand_vals, float* __restrict__ sel_h) { PDL_ENTRY
    const int row = blockIdx.x, d = threadIdx.x;
    const int b = row / npred, e = row % npred;
    if (e < ref_k[b]) {
        if (d < DF_TOPK) {
            cand_ids[row * DF_TOPK + d] = p1_ids[row * DF_TOPK + d];
            cand_vals[row * DF_TOPK + d] = p1_vals[row * DF_TOPK + d];
        }
        sel_h[row * DF_RANK + d] = p1_sel[row * DF_RANK + d];
    }
}
