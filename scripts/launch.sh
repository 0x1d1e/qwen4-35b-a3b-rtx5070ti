#!/usr/bin/env bash
# Launch exclusive Blackwell sm_120a Q4_K_M server (frozen 131,072 ctx, 16,384 max gen)
set -euo pipefail
. "$(dirname "$0")/common.sh"

PORT="${PORT:-8080}"
KV_MODE="${KV_MODE:-int4}"
MODE="${MODE:-dflash2}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-11800}"
PROF_ARG=()
if [ -f "$BW_PROFILE" ]; then
  PROF_ARG=(--expert-profile "$BW_PROFILE")
elif [ -f "$QWEN4_ROOT/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin" ]; then
  PROF_ARG=(--expert-profile "$QWEN4_ROOT/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin")
fi

exec env PYTHONNOUSERSITE=1 "$PY_BIN" "$BW_SERVE" \
  --engine "$BW_ENGINE" \
  --model "$CYBER_Q4IQ" \
  --ple-gguf "$CYBER_GGUF" \
  --dflash "$DFLASH2_Q4IQ" \
  --tokenizer "$TOKENIZER_DIR" \
  --max-seq "$FROZEN_CTX" \
  --kv-mode "$KV_MODE" \
  --mode "$MODE" \
  --port "$PORT" \
  "${PROF_ARG[@]}" "$@"
