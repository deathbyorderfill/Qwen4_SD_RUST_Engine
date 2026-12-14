#!/usr/bin/env bash
# Download Qwen4-35B-A3B checkpoints + RadixArk/Qwen4-35B-A3B-Dflash2 from Hugging Face.
#
# Usage:
#   ./scripts/download_models.sh [base|nvfp2|all] [MODELS_DIR]
#
# Examples:
#   ./scripts/download_models.sh                        # DGX Spark default: Base NVFP4 + DFlash2 -> ~/models
#   ./scripts/download_models.sh nvfp2                  # DGX Spark: H32-SF4D64 (2.625 bpw) + DFlash2 -> ~/models
#   ./scripts/download_models.sh nvfp2 /workspace/models # RTX 5090 cloud pod -> /workspace/models
set -euo pipefail

MODE="${1:-base}"
MODELS_DIR="${2:-${MODELS_DIR:-$HOME/models}}"
DFLASH_DIR="${DFLASH_DIR:-$MODELS_DIR/Qwen4-35B-A3B-Dflash2}"

mkdir -p "$MODELS_DIR"

if command -v hf >/dev/null 2>&1; then
    DL=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
    DL=(huggingface-cli download)
else
    echo "Error: install huggingface_hub CLI first: pip install -U 'huggingface_hub[cli]'" >&2
    exit 1
fi

case "$MODE" in
    base|nvfp4|fp4)
        TARGET_DIR="${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4}"
        echo "==> Downloading Base NVFP4: RadixArk/Qwen4-35B-A3B-NVFP4 -> $TARGET_DIR"
        "${DL[@]}" RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$TARGET_DIR"
        ;;
    nvfp2|sf4d|fp2)
        TARGET_DIR="${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-H32-SF4D64}"
        echo "==> Downloading H32-SF4D64 (2.625 bpw): sdworld/Qwen4-35B-A3B-H32-SF4D64 -> $TARGET_DIR"
        "${DL[@]}" sdworld/Qwen4-35B-A3B-H32-SF4D64 --local-dir "$TARGET_DIR"
        ;;
    all)
        echo "==> Downloading Base NVFP4: RadixArk/Qwen4-35B-A3B-NVFP4 -> $MODELS_DIR/Qwen4-35B-A3B-NVFP4"
        "${DL[@]}" RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$MODELS_DIR/Qwen4-35B-A3B-NVFP4"
        echo "==> Downloading H32-SF4D64 (2.625 bpw): sdworld/Qwen4-35B-A3B-H32-SF4D64 -> $MODELS_DIR/Qwen4-35B-A3B-H32-SF4D64"
        "${DL[@]}" sdworld/Qwen4-35B-A3B-H32-SF4D64 --local-dir "$MODELS_DIR/Qwen4-35B-A3B-H32-SF4D64"
        ;;
    -h|--help|help)
        sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        echo "Usage: $0 [base|nvfp2|all] [MODELS_DIR]" >&2
        exit 1
        ;;
esac

echo "==> Downloading DFlash2 drafter: RadixArk/Qwen4-35B-A3B-Dflash2 -> $DFLASH_DIR"
"${DL[@]}" RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$DFLASH_DIR"

echo "==> Done! Launch with:"
echo "    DGX Spark: ./scripts/deploy.sh nvfp2-spark  (or base / darkfrost)"
echo "    RTX 5090:  ./scripts/deploy.sh nvfp2-5090   (or base-5090 / darkfrost-5090)"
