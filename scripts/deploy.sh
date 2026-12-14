#!/usr/bin/env bash
# Launch ferrite-qwen4 on DGX Spark GB10 (sm_121a) with segregated model/format presets:
#   ./scripts/deploy.sh                 # default: darkfrost (NVFP4) if present, else base (NVFP4)
#   ./scripts/deploy.sh darkfrost       # Dark-Frost-35B-NVFP4 (strict NVFP4 MoE path)
#   ./scripts/deploy.sh base            # Qwen4-35B-A3B-NVFP4  (strict NVFP4 MoE path; alias: nvfp4)
#   ./scripts/deploy.sh nvfp2           # Qwen4-35B-A3B-H32-SF4D64 (strict 2.625 bpw SF4D MoE path; alias: sf4d)
#   ./scripts/deploy.sh nvfp2-5090      # RTX 5090 (32 GiB): H32-SF4D64 + host-RAM PLE + 4x128k slots (~26.5 GiB VRAM)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${FERRITE_BIN:-$ROOT_DIR/target/release/ferrite-qwen4}"

if [[ ! -x "$BIN" ]]; then
    echo "Building release binary..."
    (cd "$ROOT_DIR" && cargo build --release)
fi

PRESET="${1:-${FERRITE_PRESET:-auto}}"
case "$PRESET" in
    darkfrost|dark-frost)
        FERRITE_MODEL="${FERRITE_MODEL:-$HOME/models/Dark-Frost-35B-NVFP4}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        ;;
    base|nvfp4|fp4)
        FERRITE_MODEL="${FERRITE_MODEL:-$HOME/models/Qwen4-35B-A3B-NVFP4}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        ;;
    nvfp2|sf4d|fp2)
        if [[ -z "${FERRITE_MODEL:-}" ]]; then
            if [[ -d "$HOME/models/Qwen4-35B-A3B-H32-SF4D64" ]]; then
                FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-H32-SF4D64"
            else
                FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP2-H16-D8-Edge4DN4"
            fi
        fi
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp2}"
        ;;
    nvfp2-5090|sf4d-5090|5090)
        FERRITE_MODEL="${FERRITE_MODEL:-$HOME/models/Qwen4-35B-A3B-H32-SF4D64}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp2}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-0}"
        export FERRITE_SLOTS="${FERRITE_SLOTS:-4}"
        export FERRITE_MAXPOS="${FERRITE_MAXPOS:-131072}"
        export FERRITE_MMAX="${FERRITE_MMAX:-2048}"
        ;;
    auto)
        if [[ -z "${FERRITE_MODEL:-}" ]]; then
            if [[ -d "$HOME/models/Dark-Frost-35B-NVFP4" ]]; then
                FERRITE_MODEL="$HOME/models/Dark-Frost-35B-NVFP4"
                FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
            else
                FERRITE_MODEL="$HOME/models/Qwen4-35B-A3B-NVFP4"
                FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
            fi
        else
            FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-auto}"
        fi
        ;;
    *)
        echo "Usage: $0 [darkfrost|base|nvfp4|nvfp2|sf4d|nvfp2-5090]" >&2
        exit 1
        ;;
esac

if [[ ! -d "$FERRITE_MODEL" ]]; then
    echo "Error: model directory not found: $FERRITE_MODEL" >&2
    exit 1
fi
export FERRITE_MODEL
export FERRITE_MOE_MODE
echo "ferrite deploy: preset=$PRESET moe_mode=$FERRITE_MOE_MODE model=$FERRITE_MODEL"
export FERRITE_DFLASH_DIR="${FERRITE_DFLASH_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}"
export FERRITE_SPEC="${FERRITE_SPEC:-dflash2}"
export FERRITE_DF_BLOCK="${FERRITE_DF_BLOCK:-8}"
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

# 8 concurrent 264k-context slots with MMAX=4096 prefill & CUDA-graphed row-invariant decode/verify
export FERRITE_SLOTS="${FERRITE_SLOTS:-8}"
export FERRITE_MAXPOS="${FERRITE_MAXPOS:-264192}"
export FERRITE_MMAX="${FERRITE_MMAX:-4096}"
export FERRITE_GDN_WY="${FERRITE_GDN_WY:-1}"
export FERRITE_GDN_WY_MIN="${FERRITE_GDN_WY_MIN:-128}"
export FERRITE_SPEC_ROWS="${FERRITE_SPEC_ROWS:-48}"
export FERRITE_GRAPH_MAX="${FERRITE_GRAPH_MAX:-64}"
export FERRITE_PREFIX="${FERRITE_PREFIX:-1}"
export FERRITE_LOAD_THREADS="${FERRITE_LOAD_THREADS:-4}"

HOST="${FERRITE_HOST:-0.0.0.0:30000}"
MODEL_NAME="${FERRITE_SERVED_MODEL:-qwen4}"

exec "$BIN" serve "$HOST" "$MODEL_NAME"
