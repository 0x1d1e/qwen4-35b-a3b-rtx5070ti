#!/usr/bin/env bash
# Build the GSQ-RCO + NVFP4 hybrid GGUF for RTX 5070 Ti 16GB (SM 12.0):
# - Preserves ISTA-DASLab GSQ-RCO routed MoE experts bit-exact (COPY) to maintain >=96.8% BF16 quality
# - Converts dense attention, GDN, shared expert, and hyper-connection projections to native SM 12.0 NVFP4
# - Also requantizes DFlash2 drafter to both Q4_0 and NVFP4 for A/B benchmarking
set -euo pipefail
. "$(dirname "$0")/common.sh"

QUANT_BIN="$LLAMA_BUILD/bin/llama-quantize"
SRC_GSQ="${1:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
OUT_DIR="${2:-$MODELS/GSQ-RCO-IQ2_S-NVFP4}"
mkdir -p "$OUT_DIR"

if [ -f "$SRC_GSQ" ]; then
  echo "Building GSQ-RCO + NVFP4 hybrid from $SRC_GSQ ..."
  "$QUANT_BIN" --allow-requantize --keep-split \
    --tensor-type "ffn_.*_exps=copy" \
    --tensor-type "per_layer_token_embd=copy" \
    --tensor-type "token_embd=copy" \
    --tensor-type "output\.weight=copy" \
    --tensor-type "attn_qkv_gate=nvfp4" \
    --tensor-type "attn_q\.weight=nvfp4" \
    --tensor-type "attn_k\.weight=nvfp4" \
    --tensor-type "attn_v\.weight=nvfp4" \
    --tensor-type "attn_output\.weight=nvfp4" \
    --tensor-type "ssm_in\.weight=nvfp4" \
    --tensor-type "ssm_out\.weight=nvfp4" \
    --tensor-type "ffn_.*_shexp\.weight=nvfp4" \
    --tensor-type "hc_.*_(down_inject|up)\.weight=nvfp4" \
    "$SRC_GSQ" "$OUT_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NVFP4.gguf" COPY "$(nproc)"
  ls -lh "$OUT_DIR"
fi

DF2_Q8="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
if [ -f "$DF2_Q8" ]; then
  if [ ! -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" ]; then
    echo "Quantizing DFlash2 Q8_0 -> Q4_0 ..."
    "$QUANT_BIN" --allow-requantize "$DF2_Q8" "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" Q4_0 "$(nproc)"
  fi
  if [ ! -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-NVFP4.gguf" ]; then
    echo "Quantizing DFlash2 Q8_0 -> NVFP4 ..."
    "$QUANT_BIN" --allow-requantize \
      --tensor-type "attn_.*=nvfp4" \
      --tensor-type "ffn_.*=nvfp4" \
      --tensor-type "fc\.weight=nvfp4" \
      "$DF2_Q8" "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-NVFP4.gguf" Q4_0 "$(nproc)"
  fi
  ls -lh "$MODELS/DFlash2/"
fi
