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

## Round 2 (same day): decode bandwidth, prefill, C4

All added to the `nvfp2-spark-fast` preset. All are default off in the binary.

Gates with every switch on:
- rowseq: PASS.
- prefilldet: 0 layers differ.
- q4-oracle: 618/708, with every hashall identical to round 1.

The kernel switches are bit-identical. The C4 scheduler switches change multi-stream text only. Single-stream greedy text is unchanged.

| Switch | What | Measured |
|---|---|---|
| `FERRITE_PF=1` | small-batch dense GEMVs (mix_out, hcr_down, shared down) prefetch their weight slab into L2 before the PDL wait | about −0.5 ms/pass |
| `FERRITE_ATTN_PF=1` | decode attention `attn_tc_pf_b` loads the next K/V tile into registers | about −0.4 ms at pos ≥ 2000 |
| `FERRITE_SFF=1` | `tc_sff_nt*`: expert gate/up + down in one persistent launch; down units start when their entry's 16 gate/up units finish | about −0.15 ms at M=1 |
| `FERRITE_HCDN2=5` | prefill HC-down with register-prefetched h (≤1024-row strips) | about +0.6 % prefill |
| `FERRITE_GDN_FAST=511` | GDN WY prep loads all activation words up front | about −2 ms per 2048-row pass |
| `FERRITE_QSA_XR=1` | QSA scorer keeps query fragments in registers | −22 % scorer time |
| `FERRITE_QSA_KEYS_MIB=16` | shrinks the QSA sub-batch so its keys stay in L2 | QSA top-k at 245K: 26.5 → 8.0 ms |
| `FERRITE_ALT_TAIL1=1` | a prompt's last row joins the next decode pass | prefill phase about −0.15 s in C4 |
| `FERRITE_ALT_GAP_MS=1700` | skips decode turns during prefill within the visible-gap budget | C4 longest gap 0.72 → about 1.4 s |
| `FERRITE_DF_SURV_TAU=0.3` + `FERRITE_DF_MIN_KEEP=2` | cut unlikely drafts in multi-stream rounds (about 26 → 18 rows per pass) | C4 tail about −0.45 s |

Measurement-only switches: `FERRITE_SCHED_TRACE=<file>`, `FERRITE_SUBPROF=1`, `FERRITE_BENCH_DEC=1,6,..`, `FERRITE_BENCH_1SLOT=1`, `FERRITE_BENCH_SPS=k`.

Real decode (accept.py, 2 interleaved runs each; token counts identical):

| Workload | Off | On |
|---|---|---|
| code | 235.5 tok/s | 248.5 tok/s |
| prose | 130.5 tok/s | 139.7 tok/s |
| structured | 313 tok/s | 341.6 tok/s |

C4 (fixed salt): 18.6 → 17.7 s. Prefill: +1–2 % from 8K to 262K.

Decode bytes ledger (single slot, pos 2000; ceiling about 248 GB/s measured):
- M=1: pass is 85 % of the ideal bytes/bandwidth time (11.80 ms vs 10.08 ms).
- M=6: 81 % (15.45 vs 12.51 ms).
- Remaining gaps:
  - M=6 expert streaming (about 80 %);
  - attention (37–45 %);
  - about 1.8 ms of latency-bound small kernels.
- At 32 rows the whole pass switches to the large-batch kernels: 30.3 ms at M=31 against 38.9 ms at M=32. Keep verify passes at ≤ 31 rows.

Prefill is not idle anywhere: the profiled stage sum equals wall time. A large prefill gain needs rewrites:
1. Fuse the MoE combine and write-back into the expert down kernel (about 35 ms of 334 at M=2048).
2. Rewrite the GDN WY prep (about 20 ms).
3. HC-down with a deterministic split-K (about 10–12 ms; not bit-identical).
4. Fuse the QSA top-k threshold into the scorer.

## Round 3 (2026-12-15): decode gaps; prefill rewrites (negative)

Added to the `nvfp2-spark-fast` preset. All switches are default off and bit-identical: rowseq PASS, prefilldet 0, oracle 618/708 with hashall identical to round 2.

| Switch | What | Measured |
|---|---|---|
| `FERRITE_SFF=3` | fused-expert kernel: CTAs take their next unit from a global counter (gate/up units first, then down); down weights are requested before the input wait | expert launch at M=1: 46.1 → 40.7 µs; M=24 at 95 % of the 248 GB/s ceiling |
| `FERRITE_SMALLM32=1` | 32-row passes stay on the small-M kernels (coalesced dense, SFF, split attention, head screen) | M=32 multi-slot: 37.5 → 29.4 ms |
| `FERRITE_GDN_PF=3` | GDN scan/conv issue their state and weight loads before the PDL wait, and prefetch the next row | GDN chain at M=6: about 34 → 25 µs per layer |
| `FERRITE_HCWB_PF=1` | HC write-back issues its 36 MoE-combine loads together instead of one after another | −0.15 to −0.3 ms per pass at M ≤ 8 |
| `FERRITE_COAL_XB=1` | 9–16-row coalesced kernels issue all input loads before the multiply chain | −0.2 to −0.3 ms at M=12–16 |

Real decode (accept.py, 4 runs each, interleaved): code 245.8 → 251.4, prose 140.3 → 143.9, structured 339.6 → 354.2 tok/s.

Decode bytes ledger:
- M=1: 87 % of the ideal pass time.
- M=6: 85 %.
- Still open:
  - decode attention (37–45 % of ceiling);
  - router/top-k (about 6 µs per layer);
  - the multi-slot HC chain (about 3 ms at M=24).

Prefill rewrites were tried in branch work `opt-pre2` (not merged). Both are bit-identical, and both gained only 0–2 %:
- **Fused MoE combine into the down kernel:** the down kernel is DRAM-bound (about 206 GB/s), so the fusion only moves the 64 MiB slot read from one kernel to another.
- **GDN WY prep:** at full size it is bandwidth-bound on the W/U stores, not latency-bound.
- **Possible latent bug:** in the baseline, `FERRITE_WY_WAVE=4` changes the `long_qsa` oracle output, so wave size is not output-invariant.

### SparkModelBench (full 7 lanes, scored locally, not submitted)

| Pillar | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| quality | 20.0 | 20.0 | 20.0 |
| fidelity | 19.5 | 19.5 | 19.5 |
| C4 | 14.6 (18.89 s) | 15.4 (17.35 s) | 15.2 (17.71 s; runs 16.97–17.75 s, random-salt noise) |
| prefill | 9.7 | 9.8 | 9.8 (6556 → 5790 tok/s, 8K → 262K) |
| decode | 8.9 | 9.4 | 9.7 (255 / 138 / 368 tok/s) |
| concurrency | 5.9 | 6.5 | 6.7 (4 streams: 394 tok/s) |
| **total** | **78.7** | **80.6** | **80.8** |

The remaining gap to the entries above is prefill (9.8 vs 11.0–11.7) and C4. Prefill is DRAM-traffic-bound between stages. The next step there is keeping intermediates on chip across stages, not more per-kernel tuning.
