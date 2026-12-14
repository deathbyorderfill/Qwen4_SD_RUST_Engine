# Native `H32-SF4D64` (`2.625 bpw`) Hessian Block-LDLQ Method for `ferrite-qwen4`

This document records our reworked near-lossless ~2.5-bit (`2.625 bpw`) routed-MoE quantization format (`H32-SF4D64`), replacing the older `3.00–3.67 bpw` `H16-FP2D8` scheme with higher accuracy, lower VRAM (`-7.03 GiB` vs Base NVFP4), and fully fused zero-spill Blackwell (`sm_121a`) warp-register LUT kernels.

---

## 1. Format Specification (`SF4D-64`, `2.625 bpw`, `-41.7%` MoE DRAM vs NVFP4)

Every routed MoE weight matrix `W [N, K]` across **all 40 layers** (`gate_proj`, `up_proj`, and `down_proj` — 30,720 matrices total):

1. **32-Point Walsh-Hadamard Transform (`H_32`):**
   - Multiply along reduction dimension `K`: `W_rot = W @ H_32` (`H_32 @ H_32 = I_32`, exact Sylvester butterfly).
   - Paired at runtime with 5-instruction warp-shuffle `H_32` (`__shfl_xor_sync` masks `1, 2, 4, 8, 16`, zero SMEM) fused directly into:
     - `moe_topk_h32_b` (before `gate_proj`/`up_proj`, zero extra kernel launch),
     - `tc_warp_moe_sf4d*_dn_h32_c{1,8}` (on `sX` cooperative load during decode/verify `M <= 31`, zero extra launch),
     - `moe_swiglu_h32_b` (during prefill `M > 31`).
2. **Sign-Factored 4D Vector Quantization (`SF4D-64`, `10 bits / 4 weights = 2.50 bpw` codes):**
   - Every 4 rotated weights `(w0, w1, w2, w3)` store **4 independent sign bits** + **6-bit magnitude-shape index (`0..63`)** into a canonical universal Gaussian `Q2.6` (`uint8 / 64.0`) 4D magnitude codebook (`64 × 4` bytes = `256 bytes`).
   - On Blackwell (`sm_121a`), all 64 centroids live permanently in **2 warp registers (`lut0`, `lut1`)** — zero shared memory, zero bank conflicts, decoded via 2× `__shfl_sync`.
   - `1/64` Q2.6 scale factor is pre-folded into `weight_scale_2` at quantization time (zero runtime division).
3. **Group-64 FP8 E4M3 Scales (`+0.125 bpw` -> `2.625 bpw` total):**
   - `weight_scale`: `uint8 [N, K/64]` positive FP8 E4M3 scales (`1..126`), shared across 4 consecutive lanes (`lane >> 2`).
   - **Coalesced 512-Element Warp-Stripe Packing (`160 B/stripe` -> `weight [N, K*5/16]`):**
     - Bytes `0..127`: `32 × uint32_t` (`128B` coalesced `w_lo`: 16 sign bits + 4×4 low shape bits per lane)
     - Bytes `128..159`: `32 × uint8_t` (`32B` coalesced `w_hi`: 4×2 high shape bits per lane)
   - *(Sibling format `SF4D-32` / `FMT=5` uses 5 shape bits = `144 B/stripe`, `2.375 bpw` total, `-47.2%` DRAM, 1 warp register LUT.)*
4. **Damped 4-Column Block-LDLQ Hessian Compensation (`damp = 0.50`):**
   - Uses 32,768 diverse calibration tokens collected via `ferrite-qwen4 dump-moe-cal` (`12 s` on GB10) to build per-layer `H_gu [2048, 2048]` and per-expert shrinkage-regularized `H_dn [512, 512]`.
   - `damp = 0.50` eliminates calibration-nullspace overfitting (cutting weight-space MSE by `-19%` and raising OOD SNR by `+0.60 dB` over `damp = 0.01`) while retaining `+3.9 dB` activation-weighted output SNR over RTN (`17.34 dB` mean output SNR across all 30,720 matrices).

---

## 2. Native Engine Support in `ferrite-qwen4`

- `kernels/fwdb.cu`: `moe_topk_h32_b`, `moe_swiglu_h32_b`.
- `kernels/tcg.cu`:
  - `tc_warp_moe_sf4d{5,6}_gu_sw_c{1,8}`: zero-spill (`REG:64, STACK:0, 4 CTAs/SM`) fused Gate+Up+SwiGLU decode/verify (`M <= 31`), reading `152B/168B` per 512 weights vs NVFP4's `288B` (`-12%` to `-24%` faster than Base NVFP4).
  - `tc_moe_sf4d{5,6}_dn_h32`: zero-spill (`REG:59–64, STACK:0, 16 CTAs/expert`) Tensor-Core (`mma16816`) `K=512` Down projection with `H_32` fused once into 8 KiB SMEM (`-16%` to `-20%` faster than Base NVFP4 across `M=1..31`).
  - `tc_pmoe_sf4d{5,6}_g{0,1}`: zero-spill (`REG:64, STACK:0`) double-buffered `cp.async` `TOK=64` Tensor-Core (`mma16816`) prefill (`M > 31`).
- `src/tc.rs`, `src/model.rs`, `scripts/deploy.sh`: automatic per-layer shape detection (`SF4D32 = 5`, `SF4D64 = 6`), strict `FERRITE_MOE_MODE=auto|nvfp4|nvfp2` isolation guard, and segregated deploy presets (`./scripts/deploy.sh darkfrost|base|nvfp2`).

---

## 3. Reproduction Commands

```bash
# 1. Dump 32k diverse calibration activations (~12s on GB10)
FERRITE_LOAD_THREADS=4 FERRITE_SPEC=off FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP4" \
  ./target/release/ferrite-qwen4 dump-moe-cal cal_tokens_32k.u32 /tmp/qwen4_cal_dump

# 2. Build Hessians & quantize all 40 layers to H32-SF4D64 (2.625 bpw, ~12 min on GB10)
docker run --rm --gpus all --memory=88g --memory-swap=88g \
  -v "$HOME/models:/models" -v "/tmp:/tmp:ro" -v "$PWD/scripts:/scripts:ro" \
  lmsysorg/sglang:qwen4 \
  python3 /scripts/quantize_h32_sf4d.py \
    --src /models/Qwen4-35B-A3B-NVFP4 \
    --hess /tmp/qwen4_hess \
    --dst /models/Qwen4-35B-A3B-H32-SF4D64 \
    --mode sf64 --damp 0.50

# 3. Serve with ferrite-qwen4 (segregated hardware & format presets)
./scripts/deploy.sh nvfp2-spark     # DGX Spark GB10 (sm_121a): H32-SF4D64, PLE on GPU, 8x264k slots (~34.2 GiB weights)
./scripts/deploy.sh nvfp2-5090      # RTX 5090 32 GiB (sm_120a): H32-SF4D64, PLE in Host RAM, 4x128k slots (~26.5 GiB total VRAM)
# Or switch back cleanly to NVFP4 anytime:
./scripts/deploy.sh darkfrost       # DGX Spark default: Dark-Frost-35B-NVFP4 (strict FERRITE_MOE_MODE=nvfp4)
./scripts/deploy.sh base            # DGX Spark: Base Qwen4-35B-A3B-NVFP4     (strict FERRITE_MOE_MODE=nvfp4)
./scripts/deploy.sh base-5090       # RTX 5090:  Base Qwen4-35B-A3B-NVFP4     (PLE in Host RAM, 2x128k)
./scripts/deploy.sh darkfrost-5090  # RTX 5090:  Dark-Frost-35B-NVFP4         (PLE in Host RAM, 2x128k)
```

---

## 4. Apples-to-Apples Benchmarks on Single DGX Spark (GB10)

| Metric (identical prompts & MX8 defaults + `DFlash2 B=8`) | Base `Qwen4-35B-A3B-NVFP4` (`4.50 bpw`) | Old `H16-FP2D8` (`3.67 bpw` `edge4_dn4`) | **New `H32-SF4D64` (`2.625 bpw`, ALL 40 layers)** |
|---|---:|---:|---:|
| **Live Model VRAM (`ferrite`)** | `41.21 GiB` | `37.84 GiB` (`-3.37`) | **`34.18 GiB` (`-7.03 GiB`)** |
| **Cold Boot** | `13.8 s` | — | **`11.3 s`** |
| **`q4-oracle` (`708` steps)** | **`634/708` (`89.55%`)** | `610/708` (`86.16%`) | **`626/708` (`88.42%`)** (`long_qsa` `63/64`, `0.024`) |
| **`GSM8K-150` (`effort=off`)** | `145/150` (`96.67%`, `74.4s`) | — | **`144/150` (`96.00%`, `66.3s` — `+12.2%` faster)** |
| **`GSM8K-150` (`effort=medium`)** | `147/150` (`98.00%`, `72.5s`) | — | **`145/150` (`96.67%`, `-1.33%`)** |
| **Raw `M=1 / M=4 / M=8 / M=16`** | `61.5 / 187.6 / 269.2 / 408.4` | — | **`63.8 / 200.1 / 282.3 / 430.4` (`+4–7%`)** |
| **`1k` Prose (greedy, 512 out)** | `104.6 tok/s` | — | **`112.0 tok/s` (`+7.1%`)** |
| **`1k` Editing (greedy, 512 out)** | `234.2 tok/s` | — | **`256.9 tok/s` (`+9.7%`)** |
| **`1k` Coding (greedy, 512 out)** | `140.9 tok/s` | — | **`139.8 tok/s` (`99.2%`)** |
| **`4-Stream` Aggregate** | `196.4 tok/s` | — | **`222.8 tok/s` (`+13.4%`)** |
| **`8-Stream` Aggregate** | `282.3 tok/s` | — | **`332.0 tok/s` (`+17.6%`)** |
| **AIME High-Effort (3-seed mean)** | `181.4 tok/s` | — | **`167.4 tok/s` (`92.3%`, peak `178.8`)** |
| **`128k` Prefill** | `6,203 tok/s` | — | `5,538 tok/s` (`89.3%`) |
| **`test-rowseq` / `test-prefilldet`** | PASS / `0/5` | — | **PASS (`0` flips, `0/634` fallbacks) / `0/5` diffs** |
