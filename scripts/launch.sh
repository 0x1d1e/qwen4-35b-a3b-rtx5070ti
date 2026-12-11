#!/usr/bin/env bash
# Launch exclusive Blackwell sm_120a Q4_K_M server (frozen 131,072 ctx, 32,768 max gen, <=70% VRAM, <=12 CPU cores, <=15 GiB host RAM)
set -euo pipefail
. "$(dirname "$0")/common.sh"

PORT="${PORT:-8989}"
HOST="${HOST:-0.0.0.0}"
KV_MODE="${KV_MODE:-int4}"
MODE="${MODE:-dflash2}"
MAX_SLOTS="${MAX_SLOTS:-1}"
SAMPLING_PRESET="${SAMPLING_PRESET:-qwen4}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-10850}"
export BW_CPU_THREADS="${BW_CPU_THREADS:-12}"
export BW_RAM_CAP_MB="${BW_RAM_CAP_MB:-15360}"
export BW_GPU_COLD_PCT="${BW_GPU_COLD_PCT:-0}"

if [ "$BW_CPU_THREADS" -gt 12 ]; then
  echo "ERROR: BW_CPU_THREADS=$BW_CPU_THREADS exceeds hard limit (12)." >&2
  exit 1
fi
if [ "$BW_RAM_CAP_MB" -gt 15360 ]; then
  echo "ERROR: BW_RAM_CAP_MB=$BW_RAM_CAP_MB exceeds hard limit (15360 MiB / 15 GiB)." >&2
  exit 1
fi

PROF_ARG=()
if [ -f "$BW_PROFILE" ]; then
  PROF_ARG=(--expert-profile "$BW_PROFILE")
fi

SAMPLE_ARGS=(--sampling-preset "$SAMPLING_PRESET")
[ -n "${DEFAULT_TEMP:-}" ] && SAMPLE_ARGS+=(--default-temperature "$DEFAULT_TEMP")
[ -n "${DEFAULT_TOP_P:-}" ] && SAMPLE_ARGS+=(--default-top-p "$DEFAULT_TOP_P")
[ -n "${DEFAULT_TOP_K:-}" ] && SAMPLE_ARGS+=(--default-top-k "$DEFAULT_TOP_K")
[ -n "${DEFAULT_PRESENCE_PENALTY:-}" ] && SAMPLE_ARGS+=(--default-presence-penalty "$DEFAULT_PRESENCE_PENALTY")
[ -n "${DEFAULT_REPETITION_PENALTY:-}" ] && SAMPLE_ARGS+=(--default-repetition-penalty "$DEFAULT_REPETITION_PENALTY")

exec env PYTHONNOUSERSITE=1 "$PY_BIN" "$BW_SERVE" \
  --host "$HOST" \
  --port "$PORT" \
  --engine "$BW_ENGINE" \
  --model "$CYBER_Q4IQ" \
  --ple-gguf "$CYBER_GGUF" \
  --dflash "$DFLASH2_Q4IQ" \
  --tokenizer "$TOKENIZER_DIR" \
  --max-seq "$FROZEN_CTX" \
  --max-tokens "$FROZEN_MAX_GEN" \
  --kv-mode "$KV_MODE" \
  --mode "$MODE" \
  --max-slots "$MAX_SLOTS" \
  "${SAMPLE_ARGS[@]}" \
  "${PROF_ARG[@]}" "$@"
