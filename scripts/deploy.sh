#!/usr/bin/env bash
# Launch ferrite-qwen4 with strictly segregated hardware (DGX Spark vs RTX 5090) & MoE format (NVFP4 vs NVFP2/SF4D) presets.
#
# DGX Spark GB10 (sm_121a, 121.6 GiB unified, PLE on GPU, 8x264k slots):
#   ./scripts/deploy.sh                   # default: nvfp2-spark-fast (H32-SF4D64, round-5 switches) if present, else darkfrost, else base
#   ./scripts/deploy.sh darkfrost         # DGX Spark + Dark-Frost-35B-NVFP4       (strict FERRITE_MOE_MODE=nvfp4)
#   ./scripts/deploy.sh base              # DGX Spark + Qwen4-35B-A3B-NVFP4        (strict FERRITE_MOE_MODE=nvfp4; alias: nvfp4)
#   ./scripts/deploy.sh nvfp2-spark       # DGX Spark + Qwen4-35B-A3B-H32-SF4D64   (strict FERRITE_MOE_MODE=nvfp2; alias: nvfp2)
#   ./scripts/deploy.sh nvfp2-spark-fast  # same model + 2026-12-14 opt-in switches (MXFP8 dense, SFP/PMQ kernels, alt scheduler)
#
# RTX 5090 (sm_120a, 32 GiB GDDR7, PLE in Host RAM via FERRITE_PLE_GPU=0):
#   ./scripts/deploy.sh nvfp2-5090        # RTX 5090 + Qwen4-35B-A3B-H32-SF4D64    (4x128k slots, ~26.5 GiB VRAM; alias: 5090)
#   ./scripts/deploy.sh base-5090         # RTX 5090 + Qwen4-35B-A3B-NVFP4         (2x128k slots, ~29.0 GiB VRAM)
#   ./scripts/deploy.sh darkfrost-5090    # RTX 5090 + Dark-Frost-35B-NVFP4        (2x128k slots, ~29.0 GiB VRAM)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${FERRITE_BIN:-$ROOT_DIR/target/release/ferrite-qwen4}"

PRESET="${1:-${FERRITE_PRESET:-auto}}"
# Default on DGX Spark (2026-12-15): H32-SF4D64 + round-5 switches (nvfp2-spark-fast) when that model is present.
if [[ "$PRESET" == auto && -z "${FERRITE_MODEL:-}" ]] && { [[ -d "$HOME/models/Qwen4-35B-A3B-H32-SF4D64" ]] || [[ -d "/workspace/models/Qwen4-35B-A3B-H32-SF4D64" ]]; }; then
    PRESET=nvfp2-spark-fast
fi
TARGET_HW="DGX Spark (sm_121a)"
BUILD_ARCH="${FERRITE_ARCH:-sm_121a}"

find_model_dir() {
    local name="$1"
    if [[ -d "$HOME/models/$name" ]]; then
        echo "$HOME/models/$name"
    elif [[ -d "/workspace/models/$name" ]]; then
        echo "/workspace/models/$name"
    else
        echo "$HOME/models/$name"
    fi
}

case "$PRESET" in
    darkfrost|dark-frost|darkfrost-spark)
        FERRITE_MODEL="${FERRITE_MODEL:-$(find_model_dir Dark-Frost-35B-NVFP4)}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-1}"
        ;;
    base|nvfp4|fp4|base-spark|nvfp4-spark)
        FERRITE_MODEL="${FERRITE_MODEL:-$(find_model_dir Qwen4-35B-A3B-NVFP4)}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-1}"
        ;;
    nvfp2-spark-fast|sf4d-fast)
        # DGX Spark + H32-SF4D64 with the 2026-12-14 opt-in switches (see docs/SF4D_COMBINED_2026-12-14.md):
        # MXFP8 dense (NVFP4 dense off), streaming SF4D64 decode + pipelined prefill experts, warp-sub 16, alternating scheduler.
        if [[ -z "${FERRITE_MODEL:-}" ]]; then
            FERRITE_MODEL="$(find_model_dir Qwen4-35B-A3B-H32-SF4D64)"
        fi
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp2}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-1}"
        export FERRITE_FP4_OUT="${FERRITE_FP4_OUT:-0}" FERRITE_FP4_Z="${FERRITE_FP4_Z:-0}" FERRITE_SHARED_FP4="${FERRITE_SHARED_FP4:-0}"
        export FERRITE_SF4D_P="${FERRITE_SF4D_P:-1}" FERRITE_PMOE_P="${FERRITE_PMOE_P:-1}"
        export FERRITE_WARP_SUB="${FERRITE_WARP_SUB:-16}" FERRITE_SCHED_ALT="${FERRITE_SCHED_ALT:-1}"
        # 2026-12-14 round 2 (docs/SF4D_COMBINED_2026-12-14.md): decode L2 prefetch / attention prefetch / fused experts,
        # prefill HC-down + GDN + QSA tweaks (all bit-identical), C4 scheduler switches.
        export FERRITE_PF="${FERRITE_PF:-1}" FERRITE_ATTN_PF="${FERRITE_ATTN_PF:-1}" FERRITE_SFF="${FERRITE_SFF:-3}"
        # round 3 (2026-12-15): work-stealing fused experts (SFF=3), 32-row passes on small-M kernels, GDN/HC-wb/coalesced early loads
        export FERRITE_SMALLM32="${FERRITE_SMALLM32:-1}" FERRITE_GDN_PF="${FERRITE_GDN_PF:-3}" FERRITE_HCWB_PF="${FERRITE_HCWB_PF:-1}" FERRITE_COAL_XB="${FERRITE_COAL_XB:-1}"
        export FERRITE_HCF="${FERRITE_HCF:-31}" FERRITE_HCF_DW="${FERRITE_HCF_DW:-3}"
        # round 5 (2026-12-15, docs/SF4D_COMBINED_2026-12-14.md): prefill expert staging, bulk-copy MXFP8 GEMMs (+1.35 GiB),
        # stream-grouped HC up + fused mixer epilogue, GDN v-conv in WY prep, last-layer tail skip on no-logits chunks (all bit-identical)
        export FERRITE_PFX="${FERRITE_PFX:-3}" FERRITE_GX3="${FERRITE_GX3:-3}" FERRITE_HCG="${FERRITE_HCG:-3}" FERRITE_PF_TAIL="${FERRITE_PF_TAIL:-1}" FERRITE_GDN_CF="${FERRITE_GDN_CF:-8}"
        export FERRITE_HCDN2="${FERRITE_HCDN2:-5}" FERRITE_GDN_FAST="${FERRITE_GDN_FAST:-511}" FERRITE_QSA_XR="${FERRITE_QSA_XR:-1}" FERRITE_QSA_KEYS_MIB="${FERRITE_QSA_KEYS_MIB:-16}"
        export FERRITE_DF_SURV_TAU="${FERRITE_DF_SURV_TAU:-0.3}" FERRITE_DF_MIN_KEEP="${FERRITE_DF_MIN_KEEP:-2}" FERRITE_ALT_TAIL1="${FERRITE_ALT_TAIL1:-1}" FERRITE_ALT_GAP_MS="${FERRITE_ALT_GAP_MS:-1700}"
        ;;
    nvfp2|nvfp2-spark|sf4d|sf4d-spark|fp2)
        if [[ -z "${FERRITE_MODEL:-}" ]]; then
            local_sf4d="$(find_model_dir Qwen4-35B-A3B-H32-SF4D64)"
            if [[ -d "$local_sf4d" ]]; then
                FERRITE_MODEL="$local_sf4d"
            else
                FERRITE_MODEL="$(find_model_dir Qwen4-35B-A3B-NVFP2-H16-D8-Edge4DN4)"
            fi
        fi
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp2}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-1}"
        ;;
    nvfp2-5090|sf4d-5090|5090)
        TARGET_HW="RTX 5090 32GiB (sm_120a)"
        BUILD_ARCH="${FERRITE_ARCH:-sm_120a}"
        FERRITE_MODEL="${FERRITE_MODEL:-$(find_model_dir Qwen4-35B-A3B-H32-SF4D64)}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp2}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-0}"
        export FERRITE_SLOTS="${FERRITE_SLOTS:-4}"
        export FERRITE_MAXPOS="${FERRITE_MAXPOS:-131072}"
        export FERRITE_MMAX="${FERRITE_MMAX:-2048}"
        ;;
    base-5090|nvfp4-5090)
        TARGET_HW="RTX 5090 32GiB (sm_120a)"
        BUILD_ARCH="${FERRITE_ARCH:-sm_120a}"
        FERRITE_MODEL="${FERRITE_MODEL:-$(find_model_dir Qwen4-35B-A3B-NVFP4)}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-0}"
        export FERRITE_SLOTS="${FERRITE_SLOTS:-2}"
        export FERRITE_MAXPOS="${FERRITE_MAXPOS:-131072}"
        export FERRITE_MMAX="${FERRITE_MMAX:-2048}"
        ;;
    darkfrost-5090|dark-frost-5090)
        TARGET_HW="RTX 5090 32GiB (sm_120a)"
        BUILD_ARCH="${FERRITE_ARCH:-sm_120a}"
        FERRITE_MODEL="${FERRITE_MODEL:-$(find_model_dir Dark-Frost-35B-NVFP4)}"
        FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-0}"
        export FERRITE_SLOTS="${FERRITE_SLOTS:-2}"
        export FERRITE_MAXPOS="${FERRITE_MAXPOS:-131072}"
        export FERRITE_MMAX="${FERRITE_MMAX:-2048}"
        ;;
    auto)
        if [[ -z "${FERRITE_MODEL:-}" ]]; then
            local_df="$(find_model_dir Dark-Frost-35B-NVFP4)"
            if [[ -d "$local_df" ]]; then
                FERRITE_MODEL="$local_df"
                FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
            else
                FERRITE_MODEL="$(find_model_dir Qwen4-35B-A3B-NVFP4)"
                FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-nvfp4}"
            fi
        else
            FERRITE_MOE_MODE="${FERRITE_MOE_MODE:-auto}"
        fi
        export FERRITE_PLE_GPU="${FERRITE_PLE_GPU:-1}"
        ;;
    -h|--help|help)
        sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        echo "Usage: $0 [darkfrost|base|nvfp2-spark|nvfp2-spark-fast|nvfp2-5090|base-5090|darkfrost-5090]" >&2
        exit 1
        ;;
esac

if [[ ! -x "$BIN" ]]; then
    echo "Building release binary for $TARGET_HW (FERRITE_ARCH=$BUILD_ARCH)..."
    (cd "$ROOT_DIR" && FERRITE_ARCH="$BUILD_ARCH" cargo build --release)
fi

if [[ ! -d "$FERRITE_MODEL" ]]; then
    echo "Error: model directory not found: $FERRITE_MODEL" >&2
    exit 1
fi

export FERRITE_MODEL
export FERRITE_MOE_MODE
export FERRITE_DFLASH_DIR="${FERRITE_DFLASH_DIR:-$(find_model_dir Qwen4-35B-A3B-Dflash2)}"
export FERRITE_SPEC="${FERRITE_SPEC:-dflash2}"
export FERRITE_DF_BLOCK="${FERRITE_DF_BLOCK:-8}"
export FERRITE_DF_ADAPTIVE="${FERRITE_DF_ADAPTIVE:-1}"
export FERRITE_PLD="${FERRITE_PLD:-1}"

# Selective mixed precision (lossless MX8 defaults):
# NVFP4 for mix_out, GDN z, shared expert; MXFP8 for qkv, attn q/k/v, HC, lm_head.
export FERRITE_DENSE_FP4="${FERRITE_DENSE_FP4:-0}"
export FERRITE_DENSE_MX8="${FERRITE_DENSE_MX8:-1}"
export FERRITE_FP4_OUT="${FERRITE_FP4_OUT:-1}"
export FERRITE_FP4_Z="${FERRITE_FP4_Z:-1}"
export FERRITE_SHARED_FP4="${FERRITE_SHARED_FP4:-1}"
export FERRITE_HC_MX8="${FERRITE_HC_MX8:-1}"
export FERRITE_HEAD_MX8="${FERRITE_HEAD_MX8:-1}"
export FERRITE_HC_UPPERM="${FERRITE_HC_UPPERM:-1}"

# Default DGX Spark 8x264k slots (overridden above for RTX 5090 32 GiB presets)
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

echo "ferrite deploy: target=\"$TARGET_HW\" preset=$PRESET moe_mode=$FERRITE_MOE_MODE ple_gpu=$FERRITE_PLE_GPU slots=${FERRITE_SLOTS}x${FERRITE_MAXPOS} mmax=$FERRITE_MMAX model=$FERRITE_MODEL"
exec "$BIN" serve "$HOST" "$MODEL_NAME"
