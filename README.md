Qwen4

Zero-dependency Rust + custom Blackwell (`sm_121a`) CUDA inference engine built from scratch for **Qwen4-35B-A3B** + **DFlash2**. The default on DGX Spark is the 2.625-bpw **H32-SF4D64** expert format ([sdworld/Qwen4-35B-A3B-H32-SF4D64](https://huggingface.co/sdworld/Qwen4-35B-A3B-H32-SF4D64) on Hugging Face); NVFP4 checkpoints (**Qwen4-35B-A3B-NVFP4**, **Dark-Frost-35B-NVFP4**) also run, on a single **NVIDIA DGX Spark (GB10, 48 SMs, 24 MiB L2, 121.6 GiB unified LPDDR5X)**.

- **Zero third-party Rust crates** (`std` only) + hand-tuned `sm_121a` CUDA kernels.
- **Cold boot in ~13–15 s** (`24×` faster than SGLang) with 8 concurrent **264k-context** slots.
- **Bit-identical row-invariant greedy decode (`FERRITE_ROWINV=1`)**: speculative verify passes (`K = 2..31`) produce the exact same tokens and top-8 logits as 1-row `FERRITE_SPEC=off` decode (`test-rowseq` PASS, 0 flips).
- **Lossless 0-TV sampled speculative decoding**: DDTree + TreeWY optimal deterministic tree coupling for `temperature > 0`.

## Benchmarks: SparkModelBench (one DGX Spark GB10, TP=1)

Ferrite rows are full 7-lane SparkModelBench runs scored locally with the leaderboard's own `leaderboard/build.py` (not submitted). Other rows are the public [SparkModelBench leaderboard](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B) entries for Qwen4-35B-A3B as of 2026-12-15. Decode and stream columns are tok/s; C4 wall is the median staggered 4-agent wall time (lower is better).

| Entry | Total | Code | Code checks | Prose | Struct. | Prefill 8K | Prefill 128K | Prefill 256K | 1 stream | 4 streams | 8 streams | C4 wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aldrise-v81 (#1) | 92.8 | 276 | 5/5 | 135 | 413 | 15,115 | 15,454 | 14,928 | 181 | 307 | 424 | 11.8 |
| aldrise-v80 | 92.3 | 285 | 4/5 | 158 | 455 | 14,012 | 15,041 | 14,608 | 190 | 336 | 498 | 11.6 |
| theapathy-v133 | 87.9 | 195 | 5/5 | 111 | 441 | 11,691 | 11,345 | 10,338 | 169 | 316 | 472 | 15.4 |
| sparkqwen-093 | 86.3 | 203 | 5/5 | 120 | 447 | 10,322 | 10,032 | 8,721 | 156 | 289 | 423 | 14.1 |
| aldrise-v592 | 85.1 | 232 | 5/5 | 124 | 408 | 9,686 | 9,762 | 9,364 | 166 | 317 | 464 | 16.5 |
| theapathy-v132 | 84.0 | 198 | 5/5 | 112 | 507 | 9,652 | 8,559 | 7,998 | 157 | 283 | 439 | 16.5 |
| **ferrite round 5, H32-SF4D64 (default)** | **83.6** | 256 | 5/5 | 137 | 367 | 8,128 | 7,411 | 7,115 | 200 | **376** | 492 | 15.1 |
| aldrise-v59 | 83.1 | 229 | 5/5 | 121 | 416 | 7,884 | 7,613 | 7,065 | 176 | 305 | 434 | 17.2 |
| lex4-mma21 | 82.8 | 198 | 5/5 | 120 | 359 | 8,354 | 7,950 | 7,270 | 119 | 286 | 372 | 15.4 |
| swift-getaway | 82.4 | 230 | 5/5 | 123 | 409 | 9,320 | 9,247 | 8,866 | 154 | 304 | 425 | 16.9 |
| ferrite round 4, H32-SF4D64 | 81.4 | 260 | 5/5 | 138 | 367 | 6,924 | 6,335 | 6,090 | 200 | 354 | 459 | 16.8 |
| ferrite round 4, NVFP4 experts | 77.9 | 192 | 4/5 | 112 | 278 | 7,384 | 6,611 | 6,441 | 142 | 275 | 401 | 18.0 |

Round 5 pillars: quality 20.0, fidelity 19.5, C4 16.7, prefill 10.7, decode 9.7, concurrency 6.9. Every round passes `test-rowseq`, `test-prefilldet` and `q4-oracle` (618/708) with bit-identical outputs to the previous round. Per-round changes and measurements: [docs/SF4D_COMBINED_2026-12-14.md](docs/SF4D_COMBINED_2026-12-14.md).

## Architecture & Key Optimizations

- **Row-Shape-Invariant Decode & Determinism** ([src/tc.rs](src/tc.rs), [src/model.rs](src/model.rs), [kernels/fwdb.cu](kernels/fwdb.cu)):
  - Consistent kernel families across `1..31` verify rows (`FERRITE_ROWINV=1`), per-token FP16 GDN state rounding (`FERRITE_GDN_ROWROUND=1`), deterministic reductions (`FERRITE_MIXWB_DET=1`, `FERRITE_ATTN_UNION_DET=1`), and 8-slot ring-buffered pinned async staging (`FERRITE_CSEG_RING=8`).
- **128B-Coalesced Small-M BF16-MMA & Zero-Spill Warp Kernels** ([kernels/tcg.cu](kernels/tcg.cu), [kernels/fwdb.cu](kernels/fwdb.cu)):
  - Double-buffered `cp.async.cg` SMEM-staged BF16-MMA (`tc_coal_dense`, `tc_coal_multi_mix`, `tc_coal_upmix`) for MXFP8/NVFP4/Q2_G32/BF16 with bit-identical K-order to `warp_tile`.
  - Fused `splitk_reduce_hc_act` on the decode `tc_coal_multi_mix` path eliminates 161 kernel launches per pass across all 81 HC layers (`hc.down` + `hc.inject` split-K reduce + `hc_act_b`, bit-exact).
  - Zero-spill 256B-coalesced `tc_warp_moe4_gu_sw_c8` and full-occupancy `tc_warp_multi_mix` (`9.2 KiB` SMEM, 32 warps/SM).
- **Tensor Core DFlash2 Drafter** ([kernels/dflash.cu](kernels/dflash.cu), [src/dflash.rs](src/dflash.rs)):
  - Register-to-register `m16n8k16` FlashAttention (`df_attn_tc` / `df_attn_tc_sk`, `Bc=32`, `BMAX=8`, `cp.async`, 0 spills) keeps 128k draft latency at **`1.94 ms`** (matching 1k).
  - 8-warp parallel `uint4` selector (`df_selector_walk` / `df_selector_tree`, default `FERRITE_DF_SAMPLED_B=16`), 4096-token modulo ring KV cache (`160 MiB` for 8 slots), and 8-slot ring-buffered pinned H2D staging.
- **Exact-Rescored 2-Bit `Q2_G32` Screened `lm_head` (`FERRITE_HEAD2=1`, `FERRITE_HEAD_Q2=1`)** ([kernels/tcg.cu](kernels/tcg.cu), [src/model.rs](src/model.rs), [kernels/fwdb.cu](kernels/fwdb.cu)):
  - Quantizes `lm_head` at load time with 2-step Lloyd-Max MSE-optimal group-32 scales (`143 MB` total — 2× smaller than NVFP4 `286 MB`), screens top-256 candidates via pre-scaled `tc_coal_dense_f4_c{1,2,4}` into BF16 logits, and re-scores exactly against MXFP8 `lm_head` (`h2_rescore`) with exact `top_p` nucleus certification (`topk64_of_nuc`) and automatic fallback (`0/634` fallbacks on `test-rowseq`, `708/708` exact `head_eq`).
- **Online Payoff Controller (`FERRITE_CTL=1`)** ([src/engine.rs](src/engine.rs)):
  - Learns verify pass latency by row count and per-confidence survival probabilities online to choose optimal chain length, Dual-SAM prompt lookup, and 0-TV DDTree + TreeWY tree sizing for both greedy and sampled streams.
- **L2-Resident Prefill (`MMAX=4096`, `FERRITE_GX=22`)** ([kernels/gemmx.cu](kernels/gemmx.cu), [kernels/fwdb.cu](kernels/fwdb.cu)):
  - Native MXFP8/NVFP4 128×128 MMA (`gx_dense`), fused Gate+Up+SiLU+NVFP4 MoE (`gx_moe_gu_sw_nv4`), fused `gx_dense_mix_wb` + 1024-row L2-resident Hyper-Connection strips, 5-barrier Schur-complement WY GDN prefill, persistent-Q 0-spill FP8 TC QSA scorer (`qsa_score_tc_x`), 256-thread private-bank radix top-512 (`qsa_topk512_256_b`), and 0-spill parallel-softmax deterministic bitonic-sorted `attn_tc_qsa_union8`.

## Quickstart

### Prerequisites
- NVIDIA Blackwell GPU: **DGX Spark GB10** (`sm_121a`, default) or **RTX 5090 32 GiB** (`FERRITE_ARCH=sm_120a`) with CUDA Toolkit (`nvcc`)
- Rust toolchain (`cargo`, `rustc`)
- Hugging Face CLI (`pip install -U "huggingface_hub[cli]"`)

### Download, Build & Serve

#### DGX Spark GB10 (`sm_121a`, 121.6 GiB unified, PLE on GPU, `8×264k` slots)
```bash
# Build (auto-detects sm_121a via nvidia-smi)
cargo build --release

# Option 1: NVFP4 (Base or Dark-Frost)
./scripts/download_models.sh base
./scripts/deploy.sh                 # Default: Dark-Frost-35B-NVFP4 if present, else Base NVFP4
./scripts/deploy.sh base            # Explicit Base Qwen4-35B-A3B-NVFP4 (strict NVFP4)

# Option 2: H32-SF4D64 (2.625 bpw MoE, -7.0 GiB VRAM, +7–18% faster prose/editing/multi-stream)
./scripts/download_models.sh nvfp2  # downloads sdworld/Qwen4-35B-A3B-H32-SF4D64 + DFlash2 -> ~/models
./scripts/deploy.sh nvfp2-spark     # strict NVFP2/SF4D path, PLE on GPU, 8x264k slots
```

#### RTX 5090 32 GiB (`sm_120a`, PLE in Host RAM via `FERRITE_PLE_GPU=0`, needs ~24+ GiB system RAM)
```bash
# Build (auto-detects sm_120a via nvidia-smi)
cargo build --release

# Option 1 (Recommended for 5090): H32-SF4D64 2.625 bpw (~15.1 GiB weights, ~26.5 GiB total w/ 4x128k slots)
./scripts/download_models.sh nvfp2 /workspace/models
./scripts/deploy.sh nvfp2-5090      # auto-finds ~/models or /workspace/models (strict NVFP2/SF4D)

# Option 2: Base NVFP4 or Dark-Frost NVFP4 (~29.0 GiB total w/ 2x128k slots)
./scripts/download_models.sh base /workspace/models
./scripts/deploy.sh base-5090       # or ./scripts/deploy.sh darkfrost-5090
```

OpenAI-compatible endpoints: `/v1/models`, `/v1/chat/completions` (streaming SSE, `<think>` reasoning, and `<tool_call>` parsing), and `/tokenize`.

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

### Optional Modes
- **Native MTP (single checkpoint, no DFlash2):** set `FERRITE_SPEC=mtp FERRITE_SPEC_K=3` before `./scripts/deploy.sh`.
- **2.625-Bit MoE (`H32-SF4D64`, recommended low-bit):** weights, quantizer and format notes are on Hugging Face: [sdworld/Qwen4-35B-A3B-H32-SF4D64](https://huggingface.co/sdworld/Qwen4-35B-A3B-H32-SF4D64) (`quantization/quantize_h32_sf4d.py`, `quantization/H32_SF4D_2P6B.md`). Download with `./scripts/download_models.sh nvfp2`.
- **Legacy 2-Bit MoE (`H16-NVFP2-Dual-G8`):** quantizer and notes in the same Hugging Face repo ([`quantization/`](https://huggingface.co/sdworld/Qwen4-35B-A3B-H32-SF4D64/tree/main/quantization)).

## Verification & Self-Tests

```bash
# Greedy row-shape invariance gate (1-row reference vs K=2..31 passes, 0 flips)
./target/release/ferrite-qwen4 test-rowseq bench/sglang_oracle.json

# Per-K latency & distortion sweep
./target/release/ferrite-qwen4 test-rowdep bench/sglang_oracle.json

# GDN race & prefill determinism stress tests
./target/release/ferrite-qwen4 test-gdnrace bench/sglang_oracle.json
./target/release/ferrite-qwen4 test-prefilldet bench/sglang_oracle.json

# Oracle logit/token parity check (short + 5.2k QSA)
FERRITE_MMAX=4096 ./target/release/ferrite-qwen4 q4-oracle bench/sglang_oracle.json

# Live HTTP benchmark
python3 bench/bench_vs_sglang.py --url http://127.0.0.1:30000 --model qwen4
```
