#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/kosal/qwen4-35b-a3b-rtx5070ti"
QUANT="$ROOT/engines/llama.cpp/build-sm120/bin/llama-quantize"
SRC="$ROOT/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
OUT="$ROOT/models/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf"
IMATRIX="$ROOT/models/imatrix_unsloth.gguf"
SPEC="$ROOT/scripts/gsq_sub10g_mtp_types.txt"

ARGS=( --allow-requantize --imatrix "$IMATRIX" )
while IFS= read -r line; do
  [ -n "$line" ] && ARGS+=( --tensor-type "$line" )
done < "$SPEC"

mkdir -p "$(dirname "$OUT")"
exec "$QUANT" "${ARGS[@]}" "$SRC" "$OUT" COPY 20
