# Reproduction Guide

## Pinned Artifacts

Place weights under `models/` (git-ignored; checksums in `benchmarks/model-pin-manifest.json`):

| Path | Source / Pin |
| :--- | :--- |
| `models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) rev `2632aa1e`, `32,891,809,632` B, SHA-256 `ec9f7bb8...` |
| `models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq` | Packed `Q4_K_M` weights for `blackwell_q4km` |
| `models/DFlash2/dflash2_q4.q4iq` | [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) rev `4f5b1a03` |
| `models/DFlash2/tokenizer-compat/` | Compatible tokenizer files |

## Build

Requires CUDA Toolkit with Blackwell (`sm_120a`) support and a GCC/Clang toolchain with AVX-VNNI:

```bash
make -C engines/blackwell_q4km
```

## Serve (OpenAI-Compatible HTTP/SSE)

Defaults from `scripts/common.sh`: `BW_VRAM_CAP_MB=10850`, `BW_RAM_CAP_MB=15360`, `BW_CPU_THREADS=12`, `BW_GPU_COLD_PCT=0`.

```bash
# Single-user persistent mode (--serve-stdin)
PORT=8080 bash scripts/launch.sh

# Multi-user continuous batching (--serve-batch --max-slots 10)
PORT=8080 MAX_SLOTS=10 bash scripts/launch.sh
```

## Benchmark

Full Wave 101 suite (`n=3` on 1K workloads + `TOOL_CALLING` + `SUSTAINED_16K` + 0-DIFF parity):

```bash
/opt/miniforge/envs/torch/bin/python3 scripts/bench_protocol_v2.py \
  --backend blackwell \
  --mode dflash2 \
  --vram-cap-mb 10850 \
  --ram-cap-mb 15360 \
  --cpu-threads 12 \
  --trials 3 \
  --select RUST_1K,CODE_1K,CODE_EDIT_1K,VERBATIM_EDIT,TOOL_CALLING,SUSTAINED_16K \
  --out benchmarks/run_wave101.json
```

Add `--occupied-sweep` to include the `8K–124K` + `112K→16K` needle-in-a-haystack sweep.

Matched `llama-server-sm120` baseline (`12` CPU threads, identical prompts):

```bash
/opt/miniforge/envs/torch/bin/python3 scripts/bench_protocol_v2.py \
  --backend llama \
  --cpu-threads 12 \
  --llama-cpu-moe 26 \
  --trials 3 \
  --select RUST_1K,CODE_1K,CODE_EDIT_1K,VERBATIM_EDIT,TOOL_CALLING \
  --out benchmarks/run_llama_matched.json
```
