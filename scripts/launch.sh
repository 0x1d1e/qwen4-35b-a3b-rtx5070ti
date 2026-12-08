#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on RTX 5070 Ti 16GB (Blackwell SM 12.0).
#
# Usage: ./scripts/launch.sh [flagship|sub10g|quality] [extra llama-server args...]
#
#   flagship : 256K ctx, DFlash2 Q8_0 (hc_mix fix), ~11.1 GiB process VRAM, 230.6 RUST_1K / 323.2 CODE_EDIT_1K / 317.0 2K
#   sub10g   : 256K ctx, -ncmoe 3 + MTP(8K) + FH32, ~9.9 GiB process VRAM (<10 GB strict), 226.2 CODE_EDIT_1K
#   quality  : 256K ctx, official GSQ-RCO-IQ2_S + DFlash2 Q8_0, ~13.6 GiB process VRAM, 310.6 CODE_EDIT_1K / 328.6 2K
set -euo pipefail
. "$(dirname "$0")/common.sh"

BIN="$LLAMA_BUILD/bin/llama-server"
FH="${LLAMA_FLASHHEAD_PATH:-$MODELS/FlashHead/gsq-rco-c1024-m243.fh.gguf}"
DF2_Q8="${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"
PROFILE="${1:-flagship}"
shift || true

export GGML_CUDA_SM120_MMVQ_MAX_Q2K=1
export GGML_CUDA_SM120_MMVQ_MAX_Q4_0=1
export GGML_CUDA_SM120_MMVQ_MAX_Q6K=1
export GGML_CUDA_SM120_MMVQ_MAX_Q8_0=1
export GGML_CUDA_SM120_MMVQ_MAX_Q4K=1
export GGML_CUDA_SM120_MMVQ_MAX_Q5K=1
export GGML_CUDA_SM120_MMVQ_MAX_IQ4XS=1
export GGML_CUDA_SM120_MMID_MAX=-1
export LLAMA_KV_RESIDENT="${LLAMA_KV_RESIDENT:-8192}"

ARGS=(
  --host 127.0.0.1 --port "${PORT:-8080}"
  -c 262144 -ngl 99 -fa on
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0
  -t 8 -tb 12 -b 256 -ub 128 -np 1 -bs --jinja --alias qwen4
  -ot "token_embd=CPU"
)

case "$PROFILE" in
  flagship)
    MODEL="${MODEL_SUB10G:-$MODELS/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf}"
    ARGS+=( -m "$MODEL" -ncmoe 0 --spec-type draft-dflash2 -md "$DF2_Q8" -ngld 99 --spec-draft-n-max 7 )
    ;;
  sub10g)
    export LLAMA_FLASHHEAD_PATH="$FH"
    export LLAMA_FLASHHEAD_PROBES="${LLAMA_FLASHHEAD_PROBES:-32}"
    export LLAMA_MTP_N_CTX="${LLAMA_MTP_N_CTX:-8192}"
    MODEL="${MODEL_SUB10G:-$MODELS/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf}"
    ARGS+=( -m "$MODEL" -ncmoe 3 --moe-cache-mib 128 --spec-type draft-mtp --spec-draft-n-max 4 )
    ;;
  quality)
    MODEL="${MODEL_GSQ:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
    ARGS+=( -m "$MODEL" -ncmoe 0 --spec-type draft-dflash2 -md "$DF2_Q8" -ngld 99 --spec-draft-n-max 7 )
    ;;
  *)
    echo "Unknown profile '$PROFILE' (use: flagship | sub10g | quality)" >&2
    exit 1
    ;;
esac

exec "$BIN" "${ARGS[@]}" "$@"
