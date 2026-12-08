#!/usr/bin/env bash
# Launch Qwen4-35B-A3B (qwen4_fast_iq + Sub10G-MTP + DFlash2 Q8_0) on RTX 5070 Ti 16GB (SM 12.0).
# Default: 128K ctx (10.70 GiB VRAM, 424.5 CODE_EDIT_1K / 380.4 RUST_1K / 359.9 2K, 0-diff parity).
# Override context via MAX_SEQ=262144 ./scripts/launch.sh (11.44 GiB VRAM, 421.7 CODE_EDIT_1K, 248K NIAH PASS).
set -euo pipefail
. "$(dirname "$0")/common.sh"

export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

Q4F_DIR="$QWEN4_ROOT/engines/qwen4_fast"
Q4F_MODELS="$MODELS/qwen4_fast"
PLE_GGUF="$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
PY_BIN="${QWEN4_PY:-/opt/miniforge/envs/ocr/bin/python3.12}"
[ -x "$PY_BIN" ] || PY_BIN="python3"

if [ ! -x "$Q4F_DIR/qwen4_fast_iq" ] || [ ! -f "$Q4F_MODELS/sub10g.q4iq" ] || [ ! -f "$Q4F_MODELS/dflash2_q8.q4iq" ]; then
  echo "[launch] Running scripts/setup_qwen4_fast.sh first..." >&2
  "$QWEN4_ROOT/scripts/setup_qwen4_fast.sh"
fi

MAX_SEQ="${MAX_SEQ:-131072}"
ENGINE_CMD="$Q4F_DIR/qwen4_fast_iq --model $Q4F_MODELS/sub10g.q4iq --ple-gguf $PLE_GGUF --dflash $Q4F_MODELS/dflash2_q8.q4iq --max-seq $MAX_SEQ --kv int4 --serve-stdin"

exec env PYTHONNOUSERSITE=1 "$PY_BIN" "$Q4F_DIR/tools/serve.py" \
  --host 127.0.0.1 --port "${PORT:-8080}" \
  --tokenizer "$Q4F_MODELS/tokenizer-compat" \
  --mode dflash2 --model-id qwen4 \
  --engine-cmd "$ENGINE_CMD" "$@"
