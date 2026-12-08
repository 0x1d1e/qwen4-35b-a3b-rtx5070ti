#!/usr/bin/env bash
export QWEN4_ROOT="${QWEN4_ROOT:-$HOME/qwen4-35b-a3b-rtx5070ti}"
export MODELS="${MODELS:-$QWEN4_ROOT/models}"
export LOGS="${LOGS:-$QWEN4_ROOT/logs}"
export LLAMA_SRC="$QWEN4_ROOT/engines/llama.cpp"
export LLAMA_BUILD="${LLAMA_BUILD:-$LLAMA_SRC/build-sm120}"
export MODEL="${MODEL:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}"
export ENGRAM="${ENGRAM:-$MODELS/GSQ-RCO-IQ2_S/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf}"
export PATH="/usr/local/cuda/bin:/usr/lib/wsl/lib:$PATH"
ensure_dirs() {
  mkdir -p "$MODELS" "$LOGS"
}
