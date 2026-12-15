# H32-SF4D64 on DGX Spark: 2026-12-14 changes

All new behaviour is behind opt-in environment switches. Defaults are unchanged, except for the new `/v1/completions` endpoint and the chat request fields listed below.

The preset `./scripts/deploy.sh nvfp2-spark-fast` turns on the measured best set:

```
FERRITE_FP4_OUT=0 FERRITE_FP4_Z=0 FERRITE_SHARED_FP4=0   # MXFP8 dense instead of NVFP4 dense (fidelity)
FERRITE_SF4D_P=1        # persistent streaming SF4D64 decode/verify expert kernels (implies FERRITE_SF4D_K)
FERRITE_PMOE_P=1        # pipelined SF4D64 prefill expert kernels, gate/up fused with routed SwiGLU + H32
FERRITE_WARP_SUB=16     # dense warp-kernel row sub-tile 16 instead of 8 (row-invariant, exact)
FERRITE_SCHED_ALT=1     # alternate prefill chunks with decode rounds while streams are decoding
```

## What changed

| Area | Files | Switch | Output |
|---|---|---|---|
| `/v1/completions` with prompt logprobs (`echo` + `logprobs`) for NLL scoring | `kernels/score.cu`, `src/{model,engine,server,main}.rs` | always on | Chat decode unchanged. `cache_salt` is added to the prefix-cache identity. Chat accepts `ignore_eos`. |
| Tensor-core SF4D64 decode experts (`tc_sfk_*`) | `kernels/tcg.cu`, `src/tc.rs`, `src/model.rs` | `FERRITE_SF4D_K` | Different arithmetic from the old warp kernels, so greedy text differs. Oracle 601 vs 599. |
| Persistent streaming decode experts (`tc_sfp_gu/dn_nt{1..4}`): 1 producer warp with bulk async copies into an mbarrier ring, 8 consumer warps | same | `FERRITE_SF4D_P` | Bit-identical to SFK |
| Pipelined prefill experts (`tc_pmq_sf4d6_g1_sw`, `tc_pmq_dn_r4`): 3-stage cp.async ring, LUT decode, K-loop specialised per live token tile | same | `FERRITE_PMOE_P` | Bit-identical to `tc_pmoe_sf4d6` |
| Alternating scheduler and chunk size | `src/engine.rs` | `FERRITE_SCHED_ALT`, `FERRITE_ALT_CHUNK` | Changes greedy output of streams decoding concurrently with a prefill |
| Review experiments (all measured as noise or worse; kept for reproducibility) | `kernels/{gemmx,tcg,fwdb}.cu`, `src/{tc,model,engine,cuda}.rs` | `FERRITE_GX_GM`, `GX_GM_MIB`, `MOE_CHUNK`, `PMOE_PF`, `PMOE_T128`, `GX_PDL_LATE`, `HOSTT`, `CHUNK_ASYNC`, `RESET_ASYNC`, `QSA_GRID`, `QSA_TCX_GX`, `ATTN_CHUNK`, `BENCH_PRE` | default off |
| Debug | | `FERRITE_SFP_MASK`, `FERRITE_SFP_GRID`, `FERRITE_NEXP_STATS`, `FERRITE_IDS_DUMP` | |

## Gates (fast set vs MXFP8-dense baseline, same binary)

- `test-rowseq`: PASS up to K=31 (every row equals its one-row reference); 0 head fallbacks.
- `test-prefilldet`: 0 layers differ across 5 reps.
- `q4-oracle`: 618/708 for both. NVFP4 dense scored 599–601.

## Speed (bench-pass, graphed, ms per pass)

| | MXFP8 baseline | fast set |
|---|---|---|
| decode M=1 | 12.46 | 11.92 |
| M=4 | 16.70 | 15.02 |
| M=6 | 21.67 | 19.54 |
| M=8 | 24.84 | 22.11 |
| M=16 | 33.77 | 28.60 |
| M=6 at pos 2000 | 20.40 | 18.32 |
| prefill M=2048 | 5578 tok/s | 6177 tok/s |

Decode expert kernels read at 189 GB/s (M=1) and 217–225 GB/s (M≥4), against a practical ceiling of about 230 GB/s. The tensor-core version before them reached 138–166 GB/s.

## SparkModelBench (full 7 lanes, scored locally, not submitted)

| Pillar | first run (NVFP4 dense) | fast set |
|---|---|---|
| quality | 20.0 | 20.0 |
| fidelity | 17.7 (red) | 19.5 (yellow; NLL 1.339 / 0.631) |
| C4 | 11.3 (30.9 s) | 14.6 (18.9 s) |
| prefill | 9.6 | 9.7 (6463 → 5643 tok/s, 8K → 262K) |
| decode | 8.3 | 8.9 (231 / 130 / 342 tok/s) |
| concurrency | 5.8 | 5.9 |
| **total** | **72.5** | **78.7** |

## Known open issues (review welcome)

- Decode M=1: dense MXFP8 stages dominate. Profiled: gdn_proj 3.3, mix_out 1.9, hcr_down 1.7, hc_read 1.3, attn_proj 1.0, router 1.0 ms. The bandwidth they achieve has not been measured yet.
- Prefill M=2048 (334 ms): `mix_wb_hc` 57 + `hc_strip` 44 ms of hyper-connection mixing, gdn_core 41, attn 29. Expert GEMMs are issue-bound at 45–54 TFLOPS.
- `tc_sfp_gu_nt4` spills 248 B (M 25–31).
- Rare boot-to-boot numeric drift (about 2 in 14 boots). Pre-existing, cause unknown.
- `<|im_end|>` appears as text with `ignore_eos`.
- Scoring requests block other streams for about 6 s per 32K tokens.
