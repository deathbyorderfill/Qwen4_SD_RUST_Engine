// Prompt scoring (/v1/completions echo + logprobs): per-row log-sum-exp over full-vocab f32 logits.
#include <cstdint>
#include <math.h>

// Merge two (max, sum of exp(x - max), argmax) partials; ties keep the lower token id.
__device__ __forceinline__ void lse_merge(float& m, float& s, int& a, float m2, float s2, int a2) {
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) { m = m2; s = s2; a = a2; return; }
    if (m2 > m) { s = s * expf(m - m2) + s2; m = m2; a = a2; }
    else { s += s2 * expf(m2 - m); if (m2 == m && a2 < a) a = a2; }
}

// One 1024-thread block per row of `lg` ([rows][V] f32). out[row] = {lse, logit of tgt[row] (0 if tgt < 0), max logit, argmax id as int bits}.
extern "C" __global__ void __launch_bounds__(1024) row_lse_f32(const float* __restrict__ lg, int V, const int* __restrict__ tgt, float* __restrict__ out) {
    const float* l = lg + (size_t)blockIdx.x * V;
    float m = -INFINITY, s = 0.f; int a = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float x = l[i];
        if (x > m) { s = (m == -INFINITY ? 0.f : s * expf(m - x)) + 1.f; m = x; a = i; }
        else { s += expf(x - m); }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        int a2 = __shfl_xor_sync(0xffffffffu, a, o);
        lse_merge(m, s, a, m2, s2, a2);
    }
    __shared__ float sm[32], ss[32]; __shared__ int sa[32];
    if ((threadIdx.x & 31) == 0) { sm[threadIdx.x >> 5] = m; ss[threadIdx.x >> 5] = s; sa[threadIdx.x >> 5] = a; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float M = sm[0], S = ss[0]; int A = sa[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); w++) lse_merge(M, S, A, sm[w], ss[w], sa[w]);
        const int t = tgt[blockIdx.x];
        float4 r;
        r.x = M + logf(S);
        r.y = (t >= 0 && t < V) ? l[t] : 0.f;
        r.z = M;
        r.w = __int_as_float(A);
        reinterpret_cast<float4*>(out)[blockIdx.x] = r;
    }
}
