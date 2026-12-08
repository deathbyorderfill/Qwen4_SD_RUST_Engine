# Native `H16-NVFP2-Dual-G8` (`FP2D8`) Method for `ferrite-qwen4`

This document records the complete quantization format, CUDA/Rust engine integration, reproduction commands, and benchmark findings for our native 2-bit MoE method (`H16-NVFP2-Dual-G8`) on `Qwen4-35B-A3B`.

---

## 1. Format Specification (`FP2D8`, `3.00 bpw`, `-33.3%` DRAM/VRAM vs NVFP4)

For each quantized routed MoE weight matrix `W [N, K]`:
1. **16-Point Walsh-Hadamard Transform (`H_16`):**
   - Multiply along the reduction dimension `K`: `W_rot = W @ H_16` (exact Sylvester `H_16`, symmetric orthogonal `H_16 @ H_16 = I_16`, exact power-of-2 scale `1/4`).
   - Paired at runtime with half-warp register-shuffle `H_16` fused directly into `moe_topk_h16_b` (before `gate_proj`/`up_proj`) and `moe_swiglu_h16_b` (before `down_proj`, when `down_proj` is `FP2D8`).
2. **Dual-Codebook Group-8 2-Bit Encoding:**
   - Every 8-element block along `K` stores one positive FP8 E4M3 scale byte (`1..126`, or `0` for an all-zero block).
   - **Bit 7 (the free sign bit of every E4M3 scale byte)** dynamically selects the per-block 2-bit codebook:
     - `bit 7 == 0` → **Codebook A:** `{+0.5, +1.5, -0.5, -1.5}` (tight Gaussian blocks, ~54.4% of blocks)
     - `bit 7 == 1` → **Codebook B:** `{+0.5, +2.5, -0.5, -2.5}` (heavy-tailed blocks, ~45.6% of blocks)
   - `weight`: `uint8 [N, K/4]`, 4 codes/byte LSB-first (`0=+lo`, `1=+hi`, `2=-lo`, `3=-hi`)
   - `weight_scale`: `uint8 [N, K/8]`, `(cb_bit << 7) | e4m3_pos_byte`
   - `weight_scale_2`: `float32` scalar, `amax / (448.0 * 2.5)`
3. **Exhaustive Per-Block Quantization:**
   - Globally MSE-optimal search over all `2 × 126 = 252` `(codebook, E4M3 scale)` pairs per 8-element block.
   - Achieves **`mean_cos = 0.96543`** and **`mean_rel_err = 0.26065`** across all 30,720 Qwen4-35B-A3B matrices (`-31.2%` lower squared error than `lm20` g16's `0.3143`).

---

## 2. Recommended Mixed-Precision Layout (`--mode edge4_dn4`, Lossless)

Sensitivity sweeps showed `down_proj` + edge layers `0, 1, 38, 39` cause >60% of quantization logit error, while `gate_proj + up_proj` account for ~72% of MoE runtime:
- **Layers `2..37` `gate_proj` & `up_proj`:** Native `H16-FP2D8` (`3.00 bpw`, `-33.3%` DRAM)
- **Layers `0, 1, 38, 39` (all) + all `down_proj`:** Native `NVFP4` (`4.50 bpw`)
- **Result:** 100% data-free (zero calibration, zero training, zero overfitting), `-3.37 GiB` live VRAM (`37.84 GiB` vs `41.21 GiB`), **`q4-oracle` `610/708` (`mean|dlp| = 0.2425`)**.

---

## 3. Native Engine Support in `ferrite-qwen4`

Already compiled into `ferrite-qwen4` (zero regression on Base NVFP4):
- `kernels/tcg.cu`:
  - `FMT = 2` (`FP2D8`) with bit-exact integer E4M3→BF16 decode (`(b << 4) + 0x3C00`, `lo = s - 0x80`, 1 packed `hmul2u` per 16 weights).
  - Dedicated `R=64` (`256` K-elements/iter) streaming `warp_tiles_fp2d8` (`tc_moe2_*`): full 64B `ldw16` weight loads + full 32B-sector `ldw8` scale loads + streaming per-group decode (`+4%` to `+8.6%` faster raw decode passes vs Base NVFP4 across `M=1..16`).
  - Pipelined prefill kernel `tc_pmoe2_g{0,1}_s{2,3}`.
- `kernels/fwdb.cu`:
  - `moe_topk_h16_b`: fuses `H_16` into `moe_topk_b` (zero extra kernel launches).
  - `moe_swiglu_h16_b`: fuses `H_16` into SwiGLU on routed experts only (used when `down_proj` is `FP2D8`).
- `src/model.rs` & `src/tc.rs`:
  - Automatic per-layer and per-projection (`gate/up` vs `down`) format detection directly from safetensors tensor shapes (`K/4` + `K/8` → `FP2D8` + `H_16`; `K/2` + `K/16` → `NVFP4`).

---

## 4. How to Reproduce from Base `Qwen4-35B-A3B-NVFP4`

### Quantize (100% data-free, ~10–14 min on GB10)
```bash
docker run --rm --gpus all --memory=88g --memory-swap=88g \
  -v "$HOME/models:/models" \
  -v "$PWD/scripts:/scripts" \
  lmsysorg/sglang:qwen4 \
  python3 /scripts/quantize_h16_nvfp2_d8.py \
    --src /models/Qwen4-35B-A3B-NVFP4 \
    --dst /models/Qwen4-35B-A3B-NVFP2-H16-D8-Edge4DN4 \
    --mode edge4_dn4
```
*(Use `--mode all` for maximum compression: `-5.62 GiB` live VRAM, `35.59 GiB` loaded.)*

### Serve with `ferrite-qwen4`
```bash
# Lossless mode (exact v6 flags, 97.7% GSM8K / 95.7% HumanEval / 65.0% MATH / 0/24 DEGEN):
FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP2-H16-D8-Edge4DN4" ./scripts/deploy.sh

# High single-stream mode (adds middle-QKV FP4 + margin-verified lossless HEAD_FP4):
FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP2-H16-D8-Edge4DN4" \
FERRITE_FP4_QKV=1 FERRITE_FP4_EDGE_MX8=1 FERRITE_HEAD_FP4=1 \
  ./scripts/deploy.sh
```

---

## 5. Reference Benchmarks on One DGX Spark (GB10 `sm_121a`)

| Metric | Stock SGLang (NVFP4) | Ferrite v6 (Base NVFP4) | Ferrite v6 + `H16-FP2D8` (`Edge4+DN4`, v6 flags) | Ferrite v6 + `H16-FP2D8` (`+FP4_QKV +HEAD_FP4`) |
|---|---:|---:|---:|---:|
| **Model VRAM (`ferrite`)** | — | `41.21 GiB` | **`37.84 GiB` (`-3.37`)** | **`37.84 GiB` (`-3.37`)** |
| **Total RAM (`4×262k` / `8×264k`)** | `94.8 / 94.8 GiB` | `75.0 / 99.0 GiB` | **`71.8 / 96.1 GiB`** | `72.2 / 96.4 GiB` |
| **`GSM8K-300` (greedy)** | — | `97.67%` (`293/300`) | **`97.67%` (`293/300`)** | `97.00%` (`291/300`) |
| **`HumanEval-164` (greedy)** | — | `93.29%` (`153/164`) | **`95.73%` (`157/164`)** | `94.51%` (`155/164`) |
| **`MATH L4–5 (100)` (greedy)** | — | `62.0%` (`62/100`) | **`65.0%` (`65/100`)** | `58.0%` (`58/100`) |
| **`DEGEN-24`** | — | `0/24` | **`0/24`** | **`0/24`** |
| **4-stream aggregate** | `177.1 tok/s` | `290.0 tok/s` | **`323.4 tok/s`** | **`324.3 tok/s`** |
| **8-stream aggregate** | `283.6 tok/s` | `415.2 tok/s` | **`435.6 tok/s`** | `410.6 tok/s` |
| **1k editing / `coding_low`** | `120.1 / 70.6` | `174.3 / 113.7` | `154.7 / 109.9` | **`208.5 / 133.0`** |
| **128k coding / prose / editing** | `103 / 50 / 134` | `153 / 71 / 169` | `147 / 72 / 211` | **`168 / 92 / 195`** |
| **128k / 261k prefill** | `3848 / 3523` | **`4015 / 3814`** | `3900 / 3705` | `3877 / 3696` |
