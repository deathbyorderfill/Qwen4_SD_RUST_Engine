#include "pdl.h"
#include <stdint.h>
// ferrite basic kernels: smoke test.
extern "C" __global__ void vec_add(const float* a, const float* b, float* c, int n) { PDL_ENTRY 
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// streaming read bandwidth probe: sum of uint4 words (written once so it is not optimized away)
extern "C" __global__ void read_bw(const uint4* __restrict__ p, size_t n16, unsigned* out) { PDL_ENTRY 
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}

template <int NC> __device__ __forceinline__ void chain(int it, float (*acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    for (int i = 0; i < it; i++) {
#pragma unroll
        for (int c = 0; c < 8; c++)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[c % NC][0]), "+f"(acc[c % NC][1]), "+f"(acc[c % NC][2]), "+f"(acc[c % NC][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}
// tensor-core peak probe: each warp runs `it` iterations of 8 independent mma chains (bf16 m16n8k16 f32 acc, fp16 f16 acc,
// e4m3 m16n8k32 f32 acc); result written so nothing is optimized away.
extern "C" __global__ void mma_peak(int it, int kind, float* out) {
    float acc[8][4] = {};
    uint32_t a0 = threadIdx.x * 0x00010001u + 0x3c003c00u, a1 = a0 ^ 0x100u, a2 = a0 ^ 0x200u, a3 = a0 ^ 0x300u, b0 = a0 ^ 0x40u, b1 = a0 ^ 0x80u;
    if (kind == 0) {
        for (int i = 0; i < it; i++) {
#pragma unroll
            for (int c = 0; c < 8; c++)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    } else if (kind == 1) {
        for (int i = 0; i < it; i++) {
#pragma unroll
            for (int c = 0; c < 8; c++)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    } else if (kind == 3) { chain<1>(it, acc, a0, a1, a2, a3, b0, b1);
    } else if (kind == 4) { chain<2>(it, acc, a0, a1, a2, a3, b0, b1);
    } else if (kind == 6) { chain<4>(it, acc, a0, a1, a2, a3, b0, b1);
    } else {
        for (int i = 0; i < it; i++) {
#pragma unroll
            for (int c = 0; c < 8; c++)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    float s = 0.f;
    for (int c = 0; c < 8; c++) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s == 1.2345f) out[0] = s;
}

// Expand lm20 2-bit codes (4/byte LSB-first over {0.5, 2.0, -0.5, -2.0}) to bit-exact NVFP4 E2M1 nibbles (2/byte)
extern "C" __global__ void lm20_to_nvfp4(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t nbytes) { PDL_ENTRY
    static constexpr uint8_t LUT[4] = {1, 4, 9, 12};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nbytes; i += (size_t)gridDim.x * blockDim.x) {
        uint8_t b = src[i];
        uint8_t c0 = LUT[b & 3u], c1 = LUT[(b >> 2) & 3u], c2 = LUT[(b >> 4) & 3u], c3 = LUT[(b >> 6) & 3u];
        dst[2 * i]     = (uint8_t)(c0 | (c1 << 4));
        dst[2 * i + 1] = (uint8_t)(c2 | (c3 << 4));
    }
}
