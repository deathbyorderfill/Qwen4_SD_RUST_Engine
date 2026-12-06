#!/usr/bin/env bash
# Download the base RadixArk/Qwen4-35B-A3B-NVFP4 target model (~44 GiB)
# and RadixArk/Qwen4-35B-A3B-Dflash2 speculative drafter (~754 MiB) from Hugging Face.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TARGET_DIR="${TARGET_DIR:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4}"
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

echo "==> Downloading base target model: RadixArk/Qwen4-35B-A3B-NVFP4 -> $TARGET_DIR"
"${DL[@]}" RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$TARGET_DIR"

echo "==> Downloading DFlash2 drafter: RadixArk/Qwen4-35B-A3B-Dflash2 -> $DFLASH_DIR"
"${DL[@]}" RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$DFLASH_DIR"

echo "==> Done! Launch with: ./scripts/deploy.sh"
