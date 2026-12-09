#!/usr/bin/env bash
# Launch exclusive Blackwell sm_120a Q4_K_M server (frozen 131,072 ctx, 16,384 max gen, <=70% VRAM, <=12 CPU cores)
set -euo pipefail
. "$(dirname "$0")/common.sh"

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
KV_MODE="${KV_MODE:-int4}"
MODE="${MODE:-dflash2}"
MAX_SLOTS="${MAX_SLOTS:-1}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-9200}"
export BW_CPU_THREADS="${BW_CPU_THREADS:-12}"
export BW_GPU_COLD_PCT="${BW_GPU_COLD_PCT:-0}"

PROF_ARG=()
if [ -f "$BW_PROFILE" ]; then
  PROF_ARG=(--expert-profile "$BW_PROFILE")
fi

exec env PYTHONNOUSERSITE=1 "$PY_BIN" "$BW_SERVE" \
  --host "$HOST" \
  --port "$PORT" \
  --engine "$BW_ENGINE" \
  --model "$CYBER_Q4IQ" \
  --ple-gguf "$CYBER_GGUF" \
  --dflash "$DFLASH2_Q4IQ" \
  --tokenizer "$TOKENIZER_DIR" \
  --max-seq "$FROZEN_CTX" \
  --kv-mode "$KV_MODE" \
  --mode "$MODE" \
  --max-slots "$MAX_SLOTS" \
  "${PROF_ARG[@]}" "$@"
