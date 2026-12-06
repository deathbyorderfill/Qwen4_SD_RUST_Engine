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

// Draft causal sliding-window (W=2048) GQA attention (16 Q / 2 KV x 128) over ring-buffer KV [nslot, kv_cap, 2, 128]. grid (16, M) x 128
extern "C" __global__ void __launch_bounds__(128) df_attn(const bf16* __restrict__ q, const bf16* __restrict__ kcache, const bf16* __restrict__ vcache,
        const int* __restrict__ rpos, const int* __restrict__ rslot, int kv_cap, bf16* __restrict__ out) { PDL_ENTRY
    __shared__ float sc[DF_WIN];
    __shared__ float qs[128];
    const int h = blockIdx.x, kh = h >> 3, d = threadIdx.x, lane = d & 31, warp = d >> 5, r = blockIdx.y;
    const int end = rpos[r] + 1;
    const int k0 = end > DF_WIN ? end - DF_WIN : 0;
    const int n = end - k0;
    const bf16* kc = kcache + (size_t)rslot[r] * kv_cap * 256;
    const bf16* vc = vcache + (size_t)rslot[r] * kv_cap * 256;
    qs[d] = ld(q + (size_t)r * DF_D + h * 128 + d);
    __syncthreads();
    // 4 warps compute scores over n <= 2048 keys
    for (int t = warp; t < n; t += 4) {
        const int spos = (k0 + t) % kv_cap;
        const bf16* kr = kc + ((size_t)spos * 2 + kh) * 128;
        float a = 0.f;
#pragma unroll
        for (int i = lane; i < 128; i += 32) a += qs[i] * ld(kr + i);
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sc[t] = a * 0.08838834764831845f;
    }
    __syncthreads();
    float mc = -INFINITY;
    for (int t = d; t < n; t += 128) mc = fmaxf(mc, sc[t]);
    mc = df_block_max(mc);
    float lc = 0.f;
    for (int t = d; t < n; t += 128) { float p = expf(sc[t] - mc); sc[t] = p; lc += p; }
    lc = df_block_sum(lc);
    float oc = 0.f;
    for (int t = 0; t < n; t++) {
        const int spos = (k0 + t) % kv_cap;
        oc += sc[t] * ld(vc + ((size_t)spos * 2 + kh) * 128 + d);
    }
    out[(size_t)r * DF_D + h * 128 + d] = __float2bfloat16_rn(oc / lc);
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
// Stage 1: grid (32, N) x 256 -> each block handles a V/32 slice, outputs top-16 into tmp_ids/tmp_vals [N, 32*16].
#define DF_TOPK_CH 32
extern "C" __global__ void __launch_bounds__(256) df_topk16_p1(const float* __restrict__ logits, int V, int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) { PDL_ENTRY
    const int ch = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const int chunk = (V + DF_TOPK_CH - 1) / DF_TOPK_CH;
    const int i0 = ch * chunk, i1 = min(V, i0 + chunk);
    const float* lg = logits + (size_t)r * V;
    float tv[DF_TOPK];
    int ti[DF_TOPK];
#pragma unroll
    for (int k = 0; k < DF_TOPK; k++) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    float worst = -INFINITY;
    for (int i = i0 + tid; i < i1; i += 256) {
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
    __shared__ float rv[256];
    __shared__ int ri[256], rwho[256];
    int ptr = 0;
    const size_t ob = ((size_t)r * DF_TOPK_CH + ch) * DF_TOPK;
    for (int out_k = 0; out_k < DF_TOPK; out_k++) {
        rv[tid] = ptr < DF_TOPK ? tv[ptr] : -INFINITY;
        ri[tid] = ptr < DF_TOPK ? ti[ptr] : 0x7fffffff;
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
        if (tid == 0) { tmp_vals[ob + out_k] = rv[0]; tmp_ids[ob + out_k] = ri[0]; }
        if (tid == rwho[0]) ptr++;
        __syncthreads();
    }
}
// Stage 2: grid N x 256 -> merges 32*16 = 512 candidates into exact final top-16
extern "C" __global__ void __launch_bounds__(256) df_topk16_p2(const int* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int* __restrict__ cand_ids, float* __restrict__ cand_vals) { PDL_ENTRY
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
        if (tid == 0) { cand_vals[r * DF_TOPK + out_k] = rv[0]; cand_ids[r * DF_TOPK + out_k] = ri[0]; }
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
        int npred,
        int* __restrict__ out_toks,
        float* __restrict__ out_q) { PDL_ENTRY
    const int b = blockIdx.x, d = threadIdx.x;
    __shared__ int prev_tok;
    __shared__ float sc[DF_TOPK];
    if (d == 0) prev_tok = anchors[b];
    __syncthreads();
    for (int e = 0; e < npred; e++) {
        const int row = b * npred + e;
        const float ah = ld(pred_cb + (size_t)prev_tok * DF_RANK + d) * proj_h[(size_t)row * DF_RANK + d];
        for (int c = 0; c < DF_TOPK; c++) {
            const int cid = cand_ids[row * DF_TOPK + c];
            const float dot = df_block_sum(ah * ld(succ_cb + (size_t)cid * DF_RANK + d));
            if (d == 0) sc[c] = unary[row * DF_TOPK + c] + dot;
        }
        __syncthreads();
        if (d == 0) {
            int chosen = 0;
            if (greedy_mask[b]) {
                float best = sc[0];
                for (int c = 1; c < DF_TOPK; c++) if (sc[c] > best) { best = sc[c]; chosen = c; }
                for (int c = 0; c < DF_TOPK; c++) out_q[row * DF_TOPK + c] = (c == chosen) ? 1.0f : 0.0f;
            } else {
                const float inv_t = 1.0f / fmaxf(temps[b], 1e-5f);
                float mx = sc[0];
                for (int c = 1; c < DF_TOPK; c++) mx = fmaxf(mx, sc[c]);
                float z = 0.f;
                float p[DF_TOPK];
                for (int c = 0; c < DF_TOPK; c++) { p[c] = expf((sc[c] - mx) * inv_t); z += p[c]; }
                const float u = uniforms[row];
                float cum = 0.f;
                chosen = DF_TOPK - 1;
                for (int c = 0; c < DF_TOPK; c++) {
                    p[c] /= z;
                    out_q[row * DF_TOPK + c] = p[c];
                    cum += p[c];
                    if (u < cum && chosen == DF_TOPK - 1) chosen = c;
                }
            }
            const int tok = cand_ids[row * DF_TOPK + chosen];
            out_toks[row] = tok;
            prev_tok = tok;
        }
        __syncthreads();
    }
}
