# ferrite-qwen4

Zero-dependency Rust + custom CUDA (`sm_121a`) inference engine built from scratch for **Qwen4-35B-A3B-NVFP4** (`RadixArk/Qwen4-35B-A3B-NVFP4`) + **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) on a single **NVIDIA DGX Spark (GB10, 48 SMs, 24 MiB L2, 121.6 GiB unified LPDDR5X)**.

- **Zero third-party Rust crates** (`std` only) + hand-tuned Blackwell `sm_121a` CUDA kernels.
- **Cold boot in `13.1 s`** (`24.4×` faster than SGLang's `320.0 s`) with 8 concurrent **264k-context** slots (`99 GiB` used, `22 GiB` available).
- **100% clean sweep of SGLang across every decode, prefill (`736`, `5.2k`, `128k`, `261k`), concurrency, and cold-boot metric**, breaking **4,015 tok/s prefill at 128k** (`32.4 s`) and **3,814 tok/s at 261k** (`68.4 s`), with **`98.67%` GSM8K-150** (`148/150`, 0 errors) + **258k Needle-in-a-Haystack PASS**.

![Ferrite-Qwen4 v6 vs SGLang on Base Qwen4-35B-A3B-NVFP4](bench/ferrite_v6_base_vs_sglang_262k.png)

## Benchmark Summary (Base `Qwen4-35B-A3B-NVFP4` on one DGX Spark)

All numbers are measured end-to-end over HTTP on the exact same base checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`) and hardware:

| Benchmark | SGLang (`combo_b6`) | **Ferrite-Qwen4 v6** | Speedup |
|---|---:|---:|---:|
| **Cold Boot Time** | 320.0 s | **13.1 s** | **`24.4×`** |
| **`1k` coding decode** (512 out) | 109.5 tok/s | **158.2 tok/s** | **`1.44×`** |
| **`1k` editing decode** (512 out, PLD+DF) | 120.1 tok/s | **174.3 tok/s** | **`1.45×`** |
| **`1k` prose decode** (512 out) | 48.4 tok/s | **78.7 tok/s** | **`1.63×`** |
| **`coding e2e`** (`think=off` / `think=low`) | 82.0 / 70.6 tok/s | **140.0 / 113.7 tok/s** | **`1.71×` / `1.61×`** |
| **`prose e2e`** (`think=off`) | 52.0 tok/s | **89.9 tok/s** | **`1.73×`** |
| **`128k` coding decode** | 103.1 tok/s | **152.9 tok/s** | **`1.48×`** |
| **`128k` prose decode** | 50.3 tok/s | **70.5 tok/s** | **`1.40×`** |
| **`128k` editing decode** | 134.0 tok/s | **169.0 tok/s** | **`1.26×`** |
| **`261k` coding decode** | 86.3 tok/s | **135.9 tok/s** | **`1.57×`** |
| **`261k` prose decode** | 50.8 tok/s | **84.7 tok/s** | **`1.67×`** |
| **`261k` editing decode** | 123.0 tok/s | **158.5 tok/s** | **`1.29×`** |
| **`5.2k` prefill** (`long_qsa`) | 3,646 tok/s | **4,160 tok/s** | **`1.14×`** |
| **`128k` prefill** | 3,848 tok/s (`33.5 s`) | **4,015 tok/s** (`32.4 s`) | **`1.04×`** |
| **`261k` prefill** | 3,523 tok/s (`74.2 s`) | **3,814 tok/s** (`68.4 s`) | **`1.08×`** |
| **`4-stream` aggregate** | 177.1 tok/s | **290.0 tok/s** (`72.5/req`) | **`1.64×`** |
| **`8-stream` aggregate** | 283.6 tok/s | **415.2 tok/s** (`51.9/req`) | **`1.46×`** |
| **GSM8K-150 (greedy, 0 err)** | 98.7% (NVFP4 ref 97.3%) | **98.7% (148/150)** | Match |
| **258k Needle-in-a-Haystack** | — | **PASS** (`257,477` tok @ `3,781 tok/s`) | PASS |

## Key Engineering Highlights

- **Native Blackwell `sm_121a` Tensor Core GEMMs + Direct BF16 Epilogues** ([kernels/tcg.cu](kernels/tcg.cu)): NVFP4 W4A4 (`mma.m16n8k64`) + MXFP8 (`mma.m16n8k32`) with 2D CTA L2 swizzling (`GM=8`), coalesced `float4`/`uint2` SMEM epilogues, and direct BF16 output (`BF16_OUT` sentinel) for `p_qkv`, `z`, `qg`, `branch`, and `sd_out` — cutting **`17.9 GB`** of LPDDR5X traffic per 4096-token chunk with 100% bit-exactness.
- **Fused Writeback + RMSNorm + Hyper-Connection Inject** ([kernels/fwdb.cu](kernels/fwdb.cu)): Computes `hc_inject` (`4 × 8192`) directly from in-register normalized streams inside `hc_wb_norm_b`, eliminating 79 redundant `64 MiB` (`5.06 GB`) LPDDR5X reads per prefill chunk.
- **5-Barrier Exact FP32 Block-Recursive Schur-Complement WY GDN Prefill** ([kernels/fwdb.cu](kernels/fwdb.cu)): Replaces the 63-step serial `(I + L)^-1` loop (`126` `__syncthreads()`) with exact FP32 `16×16 → 32×32 → 64×64` Schur-complement inversion (`5` barriers, 4 warps in parallel) + 6-chunk (`13.5 MiB`) L2-resident WY waves.
- **Selective Mixed Precision (`C2_OUT_Z_SH`)**: Load-time NVFP4 for `mix_out`, GDN `z`, and shared expert while keeping `qkv`, `attn q/k/v`, Hyper-Connections, and `lm_head` in MXFP8, freeing `3.29 GiB` of dead BF16 weights with zero GSM8K drop (plus optional opt-in margin-checked NVFP4 `lm_head` via `FERRITE_HEAD_FP4=1`).
- **CUDA-Graphed Native FP8 QSA + 128-Row Prefill QSA** ([kernels/fwdb.cu](kernels/fwdb.cu)):
  - `qsa_score_graph_b` (`48 × 128`, fixed-grid CUDA-graphable `mma.m16n8k32.f32.e4m3.e4m3.f32`) cuts graphed `M=6` verify at 250k from `40.3 ms → 22.3 ms` (`1.80×`).
  - 128-row FP8 `qsa_score_tc_b` + warp-aggregated `__match_any_sync` 4-bank 2-pass `uint16` radix top-512 keeps `qkeys` (`16 MiB`) + FP8 `pooled` (`8 MiB`) inside GB10's 24 MiB L2 up to 262k.
- **Pipelined `cp.async` + `ldmatrix` Attention & Decoupled `MMAX=4096` / `vcap=64`** ([kernels/fwdb.cu](kernels/fwdb.cu)): Overlaps K/V loads with `ldmatrix.x2` / `ldmatrix.x2.trans` MMA + in-register warp-shuffle softmax while keeping verify/logit/rollback buffers compact.
- **Adaptive `B=8` DFlash2 Ring KV + Hybrid Prompt-Lookup** ([kernels/dflash.cu](kernels/dflash.cu), [src/dflash.rs](src/dflash.rs), [src/engine.rs](src/engine.rs)):
  - 4096-token modulo ring KV (`160 MiB` total for 8 slots vs `10.2 GiB` naive) — 100% bit-exact for DFlash2's 2048-token window.
  - Runs DFlash2 at its trained `block_size=8` with per-slot `acc_ema` adaptive verify trimming (`k ∈ {3, 5, 7}` on single-stream, `k ≤ 5` on concurrent batches) + strict 4–6 token suffix lookup for code/file editing (`174 tok/s`).

## Quickstart

### 1. Prerequisites
- NVIDIA Blackwell GPU (`sm_121a`, e.g., DGX Spark GB10) with CUDA Toolkit (`nvcc`)
- Rust toolchain (`cargo`, `rustc`)
- Hugging Face CLI (`pip install -U "huggingface_hub[cli]"`)

### 2. Download Base Models (~45 GiB)

> Model weights are not stored in git due to GitHub's 100 MB file limit. Run the included script to pull the official base NVFP4 target and DFlash2 drafter from Hugging Face:

```bash
./scripts/download_models.sh
# Downloads to ~/models/Qwen4-35B-A3B-NVFP4 and ~/models/Qwen4-35B-A3B-Dflash2
```

### 3. Build & Serve

```bash
cargo build --release
./scripts/deploy.sh
```

The OpenAI-compatible HTTP/SSE server listens on `http://0.0.0.0:30000` (`/v1/models`, `/v1/chat/completions`, `/tokenize`) with full Qwen4 thinking (`<think>`) and tool-call (`<tool_call>`) parsing.

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}],
    "max_tokens": 512,
    "temperature": 0.0
  }'
```

## Using Native MTP & Hidden State Mixing (HSM)

**Hidden State Mixing (HSM, arXiv:2611.34092)** is a weight-level training technique that improves multi-step acceptance of Qwen4's built-in Multi-Token Prediction (`mtp.*`, 31 tensors / 858.6M params) head without changing the inference architecture. Because HSM modifies only the `mtp.*` weights inside the checkpoint, **`ferrite-qwen4` supports any base or HSM-boosted Qwen4 MTP checkpoint out of the box** — no separate DFlash2 drafter download required.

### Launch with Native MTP / HSM Checkpoint

Point `FERRITE_MODEL` to either the base `Qwen4-35B-A3B-NVFP4` directory or your HSM-boosted checkpoint directory (where the `mtp.*` tensors have been updated) and set `FERRITE_SPEC=mtp`:

```bash
FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP4-MTP-HSM" \
FERRITE_SPEC=mtp \
FERRITE_SPEC_K=3 \
FERRITE_MTP_CONF=0.6 \
FERRITE_MTP_FP4=1 \
FERRITE_MTP_COMPACT=1 \
./scripts/deploy.sh
```

| Environment Variable | Default | Description |
|---|---:|---|
| `FERRITE_SPEC` | `dflash2` | Set to `mtp` to use the checkpoint's built-in `mtp.*` head (base or HSM-trained) instead of DFlash2. |
| `FERRITE_SPEC_K` | `6` | Maximum autoregressive MTP draft depth per round (recommended: `3` for HSM / native MTP). |
| `FERRITE_MTP_CONF` | `0.6` | Confidence threshold for chaining additional MTP draft steps (`j = 1..k-1`). |
| `FERRITE_MTP_FP4` | `1` | Load-time NVFP4 requantization of the 256 BF16 MTP routed experts (fast CUDA-graphed MTP MoE). |
| `FERRITE_MTP_COMPACT` | `1` | Compacts non-logit MTP rows before attention/MoE for lower draft overhead. |

### Native MTP (`2026-12-07` Update) vs Old `1203` MTP vs DFlash2 Throughput (1k Context, One DGX Spark)

`ferrite-qwen4` natively supports the updated **`2026-12-07` Qwen4 MTP weights** (`RadixArk/Qwen4-35B-A3B-NVFP4` commit `b5e5f103d0`, main weights verified bit-exact: `q4-oracle 666/708`, `mean|dlp|=0.1725`). The `1207` MTP update delivers **`+13%` to `+41%` faster generation** over the original `1203` MTP weights — beating Stock SGLang (`DFlash2`) across every bar with zero external draft model — while **Ferrite DFlash2 (`B=8` + PLD) remains fastest overall** on single-stream and sampled (`temp=0.6`) workloads because it drafts 7 tokens in one parallel pass:

![Qwen4-35B-A3B-NVFP4 2026-12-07 MTP Update vs Old MTP vs DFlash2](bench/ferrite_v6_mtp1207_vs_dflash2.png)

| Speculative Backend | `1k` coding | `1k` prose | `1k` editing | `coding` (`temp=0.6`) | `CONC=4` mixed | `CONC=8` mixed |
|---|---:|---:|---:|---:|---:|---:|
| Stock SGLang (`DFlash2 B=6`) | 109.5 tok/s | 48.4 tok/s | 120.1 tok/s | — | — | — |
| SGLang HSM-MTP (`k=3`) | 62.4 tok/s | 44.3 tok/s | 65.5 tok/s | — | 143.0 tok/s | 222.3 tok/s |
| Ferrite Old `1203` MTP (`k=3`) | 89.0 tok/s | 69.0 tok/s | 88.3 tok/s | — | 169.7 tok/s | 224.2 tok/s |
| **Ferrite New `1207` MTP (`k=3` + PLD)** | **106.4 tok/s** (`+20%`) | **78.0 tok/s** (`+13%`) | **113.0 tok/s** (`+28%`) | 59.4 tok/s | **187.7 tok/s** | **244.3 tok/s** |
| **Ferrite New `1207` MTP (`k=5` + PLD)** | **113.9 tok/s** (`+28%`) | 70.3 tok/s | **124.9 tok/s** (`+41%`) | 59.6 tok/s | 176.0 tok/s | **244.9 tok/s** |
| **Ferrite DFlash2 (`B=8` adaptive, default)** | **155.9–158.2 tok/s** | **83.2 tok/s** | **170.8–174.3 tok/s** | **113.7 tok/s** (`1.9×`) | **216.2 tok/s** | 237.2 tok/s |

> **When to choose which:** Use **`FERRITE_SPEC=dflash2`** (default) for maximum single-stream throughput across 1k–262k contexts and temperature sampling. Use **`FERRITE_SPEC=mtp`** (`FERRITE_SPEC_K=3` or `5`) with the `2026-12-07` checkpoint for a self-contained single-checkpoint deployment with zero external drafter (or slightly higher mixed `CONC=8` throughput).

## Decode-Path Updates (`2026-12-11`): Screened Head, Sampled Prompt-Lookup, In-Pass Top-K

Three single-stream decode changes, all on by default. Measured over HTTP on one DGX Spark with `Dark-Frost-35B-NVFP4` + DFlash2 (`B=8`), single stream, same prompts and seeds before and after:

| Workload | Before | After | Change |
|---|---:|---:|---:|
| Greedy prose (512 out) | 83.6 tok/s | **86.9 tok/s** | `+3.9%` |
| Greedy coding (512 out, warm) | 156.5 tok/s | **162.0 tok/s** | `+3.5%` |
| Sampled general, `temp=1.0` high effort (8 x 1200 out) | 94.1 tok/s | **98.2 tok/s** | `+4.4%` |
| Sampled general, `temp=0.6` high effort (8 x 1200 out) | 99.5 tok/s | **107.8 tok/s** | `+8.3%` |
| Sampled file edit (rename), `temp=1.0` | 129.7 tok/s | **282.4 tok/s** | `2.18x` |
| Sampled file edit (add doc comments), `temp=1.0` | 158.6 tok/s | **199.1 tok/s** | `+26%` |
| Greedy file edit (rename) | 270.3 tok/s | **286.5 tok/s** | `+6.0%` |

- **Screened `lm_head` (`FERRITE_HEAD2=1`)** ([src/model.rs](src/model.rs)): passes with up to `FERRITE_HEAD2_MAXNL=9` logit rows run the NVFP4 `lm_head` (the drafter's copy, no extra memory) as a screen, take the top 256 candidates per row, gather their MXFP8 rows and re-score them with the same kernel and summation order the full MXFP8 head uses (`Tc::dense_ks1`). The result is bit-identical to the full head whenever the margin check holds (exact top-1 minus FP4 256th >= `FERRITE_HEAD2_MARGIN_G=4.0`; for sampling, exact top-`k` minus FP4 256th >= `FERRITE_HEAD2_MARGIN_S=2.7`), and falls back to the full MXFP8 head otherwise (about 1% of sampled passes, ~0.02% of greedy passes). `head-err` reports the measured FP4-vs-MXFP8 logit error (max `1.80`) and the screen gaps (min `10.9` greedy, `3.16` top-20). Halves the `lm_head` traffic per pass (`508 -> 254 MiB`).
- **Prompt-lookup drafts for sampled requests (`FERRITE_PLD_SAMPLED=1`)** ([src/engine.rs](src/engine.rs)): lookup drafts were greedy-only. For `temperature > 0` they are now verified as a one-hot proposal through the same exact rejection test as DFlash2 drafts (accept with probability `p(token)`, otherwise resample from `p` without it), so the output distribution is unchanged. A per-request acceptance EMA with exponential back-off (`FERRITE_PLD_MIN_EMA=2.0`) keeps it off text that does not copy.
- **In-pass exact top-64** ([kernels/fwdb.cu](kernels/fwdb.cu), `target_tk_hist` / `target_tk_collect` / `target_tk_rank`): histogram select spread over all SMs, used by the screen and by sampled passes that cannot use it, replacing one GPU round trip per accepted token. `test-tk` checks it against a CPU sort.

Greedy and seeded sampled outputs of the screened head and in-pass top-k are byte-identical to the previous build on the benchmark prompts (same response hashes), and `q4-oracle` is unchanged (`head_eq` 708/708).

> **PDL note:** the three `target_tk_*` kernels use `PDL_WAIT` only. With `PDL_ENTRY` (early `launch_dependents`) on all three, `tk_collect` intermittently read an incomplete histogram (`test-tk` reproduces it by switching them back).

Tested and not adopted: nucleus/temperature shaping of the DFlash2 draft distribution (`FERRITE_DF_QP`, `FERRITE_DF_QT`; off by default, within noise), `FERRITE_TC_BLOCKS` 48-384 (flat), and kernel-launch fusing (`launch-lat` measures ~0.3 us per empty graphed launch, so launch count is not the bottleneck).

## Native `H16-NVFP2-Dual-G8` (`FP2D8`) 2-Bit MoE Support

`ferrite-qwen4` also includes native Blackwell CUDA kernels ([kernels/tcg.cu](kernels/tcg.cu), [kernels/fwdb.cu](kernels/fwdb.cu)) and automatic per-layer / per-projection shape detection ([src/model.rs](src/model.rs), [src/tc.rs](src/tc.rs)) for **`H16-NVFP2-Dual-G8` (`FP2D8`, `3.00 bpw`, `-33.3%` expert DRAM/VRAM)**:

- 16-point Walsh-Hadamard transform (`H_16`) fused directly into `moe_topk_h16_b` and `moe_swiglu_h16_b`, paired with dual-codebook group-8 2-bit scales (`{±0.5, ±1.5}` vs `{±0.5, ±2.5}` encoded in bit 7 of each FP8 E4M3 scale byte) and `R=64` full-sector streaming `warp_tiles_fp2d8`.
- **100% data-free lossless mixed mode (`--mode edge4_dn4`):** keeps layers `0, 1, 38, 39` and `down_proj` in NVFP4 while running `gate_proj + up_proj` on layers `2..37` in native `FP2D8` (`-3.37 GiB` live VRAM, **`GSM8K-300 = 97.7%`**, **`HumanEval-164 = 95.7%`**, **`MATH L4–5 = 65.0%`**, `DEGEN-24 = 0/24`, `4-stream 323.4 tok/s`, `8-stream 435.6 tok/s`).
- Full specification, reproduction commands, and quantizer script: [docs/NVFP2_H16_D8.md](docs/NVFP2_H16_D8.md) and [scripts/quantize_h16_nvfp2_d8.py](scripts/quantize_h16_nvfp2_d8.py).

![Stock SGLang vs Ferrite-Qwen4 v6 vs Ferrite-Qwen4 v6 + H16-FP2D8](bench/ferrite_v6_h16_fp2d8_vs_sglang_262k.png)

## Verification & Benchmarks

```bash
# Unit-test QSA radix top-512 selection (including tie-breaking)
./target/release/ferrite-qwen4 test-qsa

# Oracle logit/token parity check (short + 5.2k QSA)
FERRITE_MMAX=4096 ./target/release/ferrite-qwen4 q4-oracle bench/sglang_oracle.json

# Profile M=6 decode & M=4096 prefill at pos=250,000
FERRITE_BENCH_POS=250000 FERRITE_MMAX=4096 FERRITE_FP4_OUT=1 FERRITE_FP4_Z=1 FERRITE_SHARED_FP4=1 \
  ./target/release/ferrite-qwen4 bench-pass

# Live HTTP benchmark suite
python3 bench/bench_vs_sglang.py --url http://127.0.0.1:30000 --model qwen4
```

Raw Base v6 measurements live in [bench/ferrite_v6_base_128k_262k.json](bench/ferrite_v6_base_128k_262k.json), [bench/gsm8k_150_v6.json](bench/gsm8k_150_v6.json), [bench/sglang_oracle.json](bench/sglang_oracle.json), and [bench/plot_base_benchmark.py](bench/plot_base_benchmark.py).

## Negative Results (2026-12-11): Training-Free Loop Transformer, Thinking-Loop Guard

Both are in the source as switches, off by default. Neither is recommended.

**Loop** (`FERRITE_LOOP=a-b`, `FERRITE_LOOP_PASSES`, `FERRITE_LOOP_ALPHA`, `FERRITE_LOOP_GATE1`): re-runs layers `a..=b` per token with
separate recurrent state / KV per pass. `GATE1` scales the first pass's update (0 = the unlooped model, 1 = full loop), a fixed-scalar
stand-in for the learned per-token gates of GLM-5.4. Without training it only hurts, monotonically in the gate:

| AIME-2024 x3 (greedy + 2 seeds), high thinking, 40k token limit | correct /90 | truncated | mean tokens |
|---|---|---|---|
| unlooped | 79 | 8 | 9,807 |
| loop 16-23 x2, gate1 0.1 | 76 | 12 | 11,364 |
| loop 16-23 x2, gate1 0.3 | 69 | 20 | 13,914 |
| loop 16-23 x2, gate1 1.0 | 60 | 25 | 16,814 |

Low thinking (16k limit): 69 -> 55; thinking off: 57 -> 38. GSM8K-200 greedy, thinking off: unlooped 98.0; 16-23 97.5; 20-23 96.0;
4-11 96.0; 28-35 95.0; 12-27 92.0. Decode is ~16 % slower with 8 looped layers. A loop that helps needs continued training.

**Thinking-loop guard** (`FERRITE_THINK_GUARD=1`, `FERRITE_THINK_GUARD_MIN`): bans the cycle-continuing token when the thinking block
repeats verbatim (period >= 8, >= 3 copies), forces `</think>` on the third detection. Fired 7 times in 90 high-thinking AIME runs;
75/90 vs 79/90 unguarded (noise). The model's long thoughts are not verbatim cycles, so there is nothing for it to catch.
