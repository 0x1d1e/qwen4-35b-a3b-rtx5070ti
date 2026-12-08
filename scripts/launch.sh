#!/usr/bin/env bash
# Launch Qwen4-35B-A3B on RTX 5070 Ti 16GB (Blackwell SM 12.0).
#
# Usage: ./scripts/launch.sh [flagship|sub10g|quality|qwen4fast|qwen4fast-sub10g] [extra args...]
#
#   flagship         : 256K ctx, llama.cpp Sub10G-MTP + DFlash2 Q8_0 (10.56 GiB, 357.3-360.9 CODE_EDIT_1K / 555.5 AGENTIC_EDIT)
#   sub10g           : 128K ctx, llama.cpp Sub10G-MTP + DFlash2 Q4_0 (9.87 GiB <=10.0 GiB strict, 330.3 CODE_EDIT_1K / 333.4 2K)
#   quality          : 256K ctx, llama.cpp official GSQ-RCO-IQ2_S + DFlash2 Q8_0 (13.51 GiB, 312.2 CODE_EDIT_1K / 328.6 2K)
#   qwen4fast        : 128K ctx, patched qwen4_fast_iq Sub10G-MTP + DFlash2 Q8_0 (10.70 GiB, 424.5 CODE_EDIT_1K / 415.9 wall / 380.4 RUST_1K, 0-diff)
#   qwen4fast-sub10g : 16K ctx,  patched qwen4_fast_iq Sub10G-MTP + DFlash2 Q4_0 (9.93 GiB <=10.0 GiB strict, 402.3 CODE_EDIT_1K / 393.6 wall, 0-diff)
set -euo pipefail
. "$(dirname "$0")/common.sh"

PROFILE="${1:-flagship}"
shift || true

if [[ "$PROFILE" == "qwen4fast" || "$PROFILE" == "qwen4fast-sub10g" ]]; then
  export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:${PATH}"
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
  Q4F_DIR="$QWEN4_ROOT/engines/qwen4_fast"
  Q4F_MODELS="$MODELS/qwen4_fast"
  PLE_GGUF="$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
  PY_BIN="${QWEN4_PY:-/opt/miniforge/envs/ocr/bin/python3.12}"
  [ -x "$PY_BIN" ] || PY_BIN="python3"

  if [ ! -x "$Q4F_DIR/qwen4_fast_iq" ] || [ ! -f "$Q4F_MODELS/sub10g.q4iq" ]; then
    echo "[launch] Running scripts/setup_qwen4_fast.sh first..." >&2
    "$QWEN4_ROOT/scripts/setup_qwen4_fast.sh"
  fi

  if [[ "$PROFILE" == "qwen4fast" ]]; then
    DF_FILE="$Q4F_MODELS/dflash2_q8.q4iq"
    MAX_SEQ="${MAX_SEQ:-131072}"
  else
    DF_FILE="$Q4F_MODELS/dflash2_q4.q4iq"
    MAX_SEQ="${MAX_SEQ:-16384}"
  fi

  ENGINE_CMD="$Q4F_DIR/qwen4_fast_iq --model $Q4F_MODELS/sub10g.q4iq --ple-gguf $PLE_GGUF --dflash $DF_FILE --max-seq $MAX_SEQ --kv int4 --serve-stdin"
  exec env PYTHONNOUSERSITE=1 "$PY_BIN" "$Q4F_DIR/tools/serve.py" \
    --host 127.0.0.1 --port "${PORT:-8080}" \
    --tokenizer "$Q4F_MODELS/tokenizer-compat" \
    --mode dflash2 --model-id qwen4 \
    --engine-cmd "$ENGINE_CMD" "$@"
fi

BIN="$LLAMA_BUILD/bin/llama-server"
DF2_Q8="${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}"
DF2_Q4="${DFLASH2_MODEL_Q4:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf}"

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
    echo "Unknown profile '$PROFILE' (use: flagship | sub10g | quality | qwen4fast | qwen4fast-sub10g)" >&2
    exit 1
    ;;
esac

exec "$BIN" "${ARGS[@]}" "$@"
