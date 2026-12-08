#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on RTX 5070 Ti 16GB (Blackwell SM 12.0).
#
# Usage: ./scripts/launch.sh [flagship|sub10g|quality] [extra llama-server args...]
#
#   flagship : 256K ctx, Sub10G-MTP + DFlash2 Q8_0 (single graph + async H2D), 10.56 GiB proc VRAM, 344.7-352.2 CODE_EDIT_1K / 347.4-350.9 2K
#   sub10g   : 128K ctx, Sub10G-MTP + DFlash2 Q4_0, 9.87 GiB proc VRAM (<=10.0 GiB strict, 0 RAM experts), 330.3 CODE_EDIT_1K / 333.4 2K
#   quality  : 256K ctx, official GSQ-RCO-IQ2_S + DFlash2 Q8_0, 13.41-13.51 GiB proc VRAM, 312.2 CODE_EDIT_1K / 328.6 2K
set -euo pipefail
. "$(dirname "$0")/common.sh"

BIN="$LLAMA_BUILD/bin/llama-server"
DF2_Q8="${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"
DF2_Q4="${DFLASH2_MODEL_Q4:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf}"
PROFILE="${1:-flagship}"
shift || true

export GGML_CUDA_SM120_MMID_MAX=-1
export GGML_CUDA_GRAPH_FAST_REPLAY=1
export GGML_CUDA_GRAPH_CHUNK_SIZE=0
export GGML_CUDA_ASYNC_SET_TENSOR=1
export LLAMA_HYBRID_COPY=1
export LLAMA_KV_RESIDENT="${LLAMA_KV_RESIDENT:-8192}"

ARGS=(
  --host 127.0.0.1 --port "${PORT:-8080}"
  -ngl 99 -fa on
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0
  -t 8 -tb 12 -b 128 -ub 64 -np 1 -bs --jinja --alias qwen4
  -ncmoe 0 --spec-type draft-dflash2 -ngld 99 --spec-draft-n-max 7
)

case "$PROFILE" in
  flagship)
    MODEL="${MODEL_SUB10G:-$MODELS/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf}"
    ARGS+=( -m "$MODEL" -c 262144 -ot "token_embd=CUDA0" -md "$DF2_Q8" )
    ;;
  sub10g)
    MODEL="${MODEL_SUB10G:-$MODELS/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf}"
    ARGS+=( -m "$MODEL" -c 131072 -ot "token_embd=CPU" -md "$DF2_Q4" )
    ;;
  quality)
    export GGML_CUDA_SM120_MMVQ_MAX_Q2K=1
    export GGML_CUDA_SM120_MMVQ_MAX_Q4_0=1
    export GGML_CUDA_SM120_MMVQ_MAX_Q6K=1
    export GGML_CUDA_SM120_MMVQ_MAX_Q8_0=1
    export GGML_CUDA_SM120_MMVQ_MAX_Q4K=1
    export GGML_CUDA_SM120_MMVQ_MAX_Q5K=1
    export GGML_CUDA_SM120_MMVQ_MAX_IQ4XS=1
    MODEL="${MODEL_GSQ:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
    ARGS+=( -m "$MODEL" -c 262144 -ot "token_embd=CUDA0" -md "$DF2_Q8" )
    ;;
  *)
    echo "Unknown profile '$PROFILE' (use: flagship | sub10g | quality)" >&2
    exit 1
    ;;
esac

exec "$BIN" "${ARGS[@]}" "$@"
