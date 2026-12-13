#!/usr/bin/env bash
# Launch ferrite-qwen4 v6 serving base RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2 on DGX Spark GB10 (sm_121a).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${FERRITE_BIN:-$ROOT_DIR/target/release/ferrite-qwen4}"

if [[ ! -x "$BIN" ]]; then
    echo "Building release binary..."
    (cd "$ROOT_DIR" && cargo build --release)
fi

if [[ -z "${FERRITE_MODEL:-}" ]]; then
    if [[ -d "$HOME/models/Dark-Frost-35B-NVFP4" ]]; then
        FERRITE_MODEL="$HOME/models/Dark-Frost-35B-NVFP4"
    else
        FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP4"
    fi
fi
export FERRITE_MODEL
export FERRITE_DFLASH_DIR="${FERRITE_DFLASH_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}"
export FERRITE_SPEC="${FERRITE_SPEC:-dflash2}"
export FERRITE_DF_BLOCK="${FERRITE_DF_BLOCK:-10}"
export FERRITE_DF_ADAPTIVE="${FERRITE_DF_ADAPTIVE:-1}"
export FERRITE_PLD="${FERRITE_PLD:-1}"

# Selective mixed precision (verified 98.7% GSM8K-150 & 258k Needle PASS):
# NVFP4 for mix_out, GDN z, shared expert; MXFP8 for qkv, attn q/k/v, HC, lm_head.
export FERRITE_DENSE_FP4="${FERRITE_DENSE_FP4:-0}"
export FERRITE_DENSE_MX8="${FERRITE_DENSE_MX8:-1}"
export FERRITE_FP4_OUT="${FERRITE_FP4_OUT:-1}"
export FERRITE_FP4_Z="${FERRITE_FP4_Z:-1}"
export FERRITE_SHARED_FP4="${FERRITE_SHARED_FP4:-1}"
export FERRITE_HC_MX8="${FERRITE_HC_MX8:-1}"
export FERRITE_HEAD_MX8="${FERRITE_HEAD_MX8:-1}"
export FERRITE_HC_UPPERM="${FERRITE_HC_UPPERM:-1}"

# 8 concurrent 264k-context slots with MMAX=4096 prefill & CUDA-graphed decode/verify (vcap=256 for Dual-SAM K=248)
export FERRITE_SLOTS="${FERRITE_SLOTS:-8}"
export FERRITE_MAXPOS="${FERRITE_MAXPOS:-264192}"
export FERRITE_MMAX="${FERRITE_MMAX:-4096}"
export FERRITE_VCAP="${FERRITE_VCAP:-256}"
export FERRITE_GDN_WY="${FERRITE_GDN_WY:-1}"
export FERRITE_GDN_WY_MIN="${FERRITE_GDN_WY_MIN:-128}"
export FERRITE_SPEC_ROWS="${FERRITE_SPEC_ROWS:-256}"
export FERRITE_GRAPH_MAX="${FERRITE_GRAPH_MAX:-64}"
export FERRITE_PREFIX="${FERRITE_PREFIX:-1}"
export FERRITE_LOAD_THREADS="${FERRITE_LOAD_THREADS:-4}"

HOST="${FERRITE_HOST:-0.0.0.0:30000}"
MODEL_NAME="${FERRITE_SERVED_MODEL:-qwen4}"

exec "$BIN" serve "$HOST" "$MODEL_NAME"
