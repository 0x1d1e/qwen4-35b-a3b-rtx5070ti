#!/usr/bin/env bash
# Build Sub-10GB VRAM 100%-resident Qwen4-35B-A3B: L4-Fast MoE (7.43 GiB) + SM 12.0 NVFP4 dense/GDN/shexp/HC
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUANT="$ROOT/engines/llama.cpp/build-sm120/bin/llama-quantize"
SRC="${1:?Usage: $0 <source-gguf-Q8_0-or-BF16-or-GSQ> <out-gguf> [imatrix]}"
OUT="${2:?Usage: $0 <source-gguf> <out-gguf> [imatrix]}"
IMATRIX="${3:-}"
L4_SPEC="${L4_SPEC:-$ROOT/scripts/l4_fast_tensor_types.txt}"

ARGS=()
[ -n "$IMATRIX" ] && ARGS+=( --imatrix "$IMATRIX" )
while IFS= read -r line; do
  [ -n "$line" ] && ARGS+=( --tensor-type "$line" )
done < "$L4_SPEC"

# Native SM 12.0 NVFP4 for dense, GDN, shared experts, and hyper-connections
ARGS+=(
  --tensor-type 'blk\.\d+\.attn_(q|k|v|output|qkv_gate)\.weight=nvfp4'
  --tensor-type 'blk\.\d+\.ssm_(in|out)\.weight=nvfp4'
  --tensor-type 'blk\.\d+\.ffn_(gate|up|down)_shexp\.weight=nvfp4'
  --tensor-type 'blk\.\d+\.hc_.*\.weight=nvfp4'
  --tensor-type 'output\.weight=q6_K'
)

mkdir -p "$(dirname "$OUT")"
exec "$QUANT" "${ARGS[@]}" "$SRC" "$OUT" IQ2_S 20
