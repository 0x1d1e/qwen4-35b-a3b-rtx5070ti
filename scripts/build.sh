#!/usr/bin/env bash
# Build vendored llama.cpp exclusively for NVIDIA GeForce RTX 5070 Ti 16GB (Blackwell SM 12.0 / 120a-real)
# and Intel Core i7-14700F (AVX2 + AVX-VNNI).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/engines/llama.cpp"
BUILD="$SRC/build-sm120"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_F16=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="120a-real" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_SERVER=ON -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,/usr/local/cuda/lib64" -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,/usr/local/cuda/lib64"

cmake --build "$BUILD" -j"${JOBS:-12}" --target llama-server llama-cli llama-bench llama-quantize llama-perplexity
echo "Built SM 12.0 binaries in $BUILD/bin"
ls -lh "$BUILD/bin/llama-server" "$BUILD/bin/llama-bench" "$BUILD/bin/llama-quantize"
