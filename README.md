# ferrite-qwen4

Zero-dependency Rust + custom CUDA (`sm_121a`) inference engine built from scratch for **Qwen4-35B-A3B-NVFP4** (`RadixArk/Qwen4-35B-A3B-NVFP4`) + **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`) on a single **NVIDIA DGX Spark (GB10, 48 SMs, 24 MiB L2, 121.6 GiB unified LPDDR5X)**.

- **Zero third-party Rust crates** (`std` only) + hand-tuned Blackwell `sm_121a` CUDA kernels.
- **Cold boot in `13.3 s`** (`24.1×` faster than SGLang's `320.0 s`) with 8 concurrent **264k-context** slots (`99 GiB` used, `22 GiB` available).
- **Sweeps 1k, 128k, and 261k decode**, beats SGLang on **5.2k and 261k prefill**, and achieves **`98.67%` GSM8K-150** (0 errors) + **258k Needle-in-a-Haystack PASS**.

![Ferrite-Qwen4 v5 vs SGLang on Base Qwen4-35B-A3B-NVFP4](bench/ferrite_v5_base_vs_sglang_262k.png)

## Benchmark Summary (Base `Qwen4-35B-A3B-NVFP4` on one DGX Spark)

All numbers are measured end-to-end over HTTP on the exact same base checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`) and hardware:

| Benchmark | SGLang (`combo_b6`) | **Ferrite-Qwen4 v5** | Speedup |
|---|---:|---:|---:|
| **Cold Boot Time** | 320.0 s | **13.3 s** | **`24.1×`** |
| **`1k` coding decode** (512 out) | 109.5 tok/s | **151.2 tok/s** | **`1.38×`** |
| **`1k` editing decode** (512 out, PLD+DF) | 120.1 tok/s | **167.5 tok/s** | **`1.39×`** |
| **`1k` prose decode** (512 out) | 48.4 tok/s | **81.9 tok/s** | **`1.69×`** |
| **`128k` coding decode** | 103.1 tok/s | **145.2 tok/s** | **`1.41×`** |
| **`128k` prose decode** | 50.3 tok/s | **71.3 tok/s** | **`1.42×`** |
| **`128k` editing decode** | 134.0 tok/s | **167.3 tok/s** | **`1.25×`** |
| **`261k` coding decode** | 86.3 tok/s | **129.6 tok/s** | **`1.50×`** |
| **`261k` prose decode** | 50.8 tok/s | **64.6 tok/s** | **`1.27×`** |
| **`261k` editing decode** | 123.0 tok/s | **148.9 tok/s** | **`1.21×`** |
| **`5.2k` prefill** (`long_qsa`) | 3,646 tok/s | **4,003 tok/s** | **`1.10×`** |
| **`128k` prefill** | 3,848 tok/s | **3,749 tok/s** (`34.6 s`) | `0.97×` |
| **`261k` prefill** | 3,523 tok/s (`74.2 s`) | **3,587 tok/s** (`72.9 s`) | **`1.02×`** |
| **`4-stream` aggregate** | 177.1 tok/s | **292.1 tok/s** (`73.0/req`) | **`1.65×`** |
| **`8-stream` aggregate** | 283.6 tok/s | **408.8 tok/s** (`51.1/req`) | **`1.44×`** |
| **GSM8K-150 (greedy, 0 err)** | 98.7% (NVFP4 ref 97.3%) | **98.7% (148/150)** | Match |
| **258k Needle-in-a-Haystack** | — | **PASS** (`257,477` tok) | PASS |

## Key Engineering Highlights

- **Native Blackwell `sm_121a` Tensor Core GEMMs** ([kernels/tcg.cu](kernels/tcg.cu)): NVFP4 W4A4 (`mma.m16n8k64`) + MXFP8 (`mma.m16n8k32`) with 2D CTA L2 swizzling (`GM=8`) and coalesced `float4` SMEM epilogues.
- **Selective Mixed Precision (`C2_OUT_Z_SH`)**: Load-time NVFP4 for `mix_out`, GDN `z`, and shared expert while keeping `qkv`, `attn q/k/v`, Hyper-Connections, and `lm_head` in MXFP8, freeing `3.28 GiB` of dead BF16 weights with zero GSM8K drop.
- **CUDA-Graphed Native FP8 QSA + 128-Row Prefill QSA** ([kernels/fwdb.cu](kernels/fwdb.cu)):
  - `qsa_score_graph_b` (`48 × 128`, fixed-grid CUDA-graphable `mma.m16n8k32.f32.e4m3.e4m3.f32`) cuts graphed `M=6` verify at 250k from `40.3 ms → 22.3 ms` (`1.80×`).
  - 128-row FP8 `qsa_score_tc_b` + warp-aggregated `__match_any_sync` 4-bank 2-pass `uint16` radix top-512 keeps `qkeys` (`16 MiB`) + FP8 `pooled` (`8 MiB`) inside GB10's 24 MiB L2 up to 262k.
- **Pipelined `cp.async` + `ldmatrix` Attention & L2-Resident WY GDN Prefill** ([kernels/fwdb.cu](kernels/fwdb.cu)):
  - Decoupled `MMAX=4096` prefill chunking from compact `vcap=64` verify/logit/rollback buffers.
  - `cp.async` overlaps K/V loads with `ldmatrix.x2` / `ldmatrix.x2.trans` MMA + in-register warp-shuffle softmax.
  - 6-chunk (`13.5 MiB`) L2-resident WY waves + bit-exact BF16 `act`/`ybuf` cut GDN prefill traffic.
- **Bit-Exact DFlash2 Ring KV + Hybrid Prompt-Lookup** ([kernels/dflash.cu](kernels/dflash.cu), [src/dflash.rs](src/dflash.rs), [src/engine.rs](src/engine.rs)):
  - 4096-token modulo ring KV (`160 MiB` total for 8 slots vs `10.2 GiB` naive) — 100% bit-exact for DFlash2's 2048-token window.
  - Strict 4–6 token suffix lookup before DFlash2 fallback accelerates code/file editing to `167 tok/s`.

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

Raw Base v5 measurements live in [bench/ferrite_v5_base_128k_262k.json](bench/ferrite_v5_base_128k_262k.json), [bench/gsm8k_150_v5.json](bench/gsm8k_150_v5.json), [bench/sglang_oracle.json](bench/sglang_oracle.json), and [bench/plot_base_benchmark.py](bench/plot_base_benchmark.py).
