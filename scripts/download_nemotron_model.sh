#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="$(cd "$(dirname "$0")/.." && pwd)/assets/nemotron-model"
REPO="https://huggingface.co/eschmidbauer/parakeet-unified-en-0.6b-c/resolve/main"
FILES=(
  "encoder.onnx"
  "decoder_joint.onnx"
  "tokenizer.model"
)

mkdir -p "$MODEL_DIR"

echo "Downloading Parakeet Unified 0.6B mixed C INT8/4 model to $MODEL_DIR"
for file in "${FILES[@]}"; do
  url="$REPO/$file?download=1"
  dest="$MODEL_DIR/$file"
  echo "  - $file"
  curl -L "$url" -o "$dest"
  if [[ ! -s "$dest" ]]; then
    echo "Failed to download $file"
    exit 1
  fi
  sync
  chmod 644 "$dest"
done

echo "Download complete. Files ready in $MODEL_DIR"
