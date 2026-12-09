# Reproducing `Qwen4-35B-A3B-Cyber-Q4_K_M` on RTX 5070 Ti (`sm_120a`)

This repository targets a single pinned quantization and a single specialized runtime:

- **Exclusive Model**: [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, rev `2632aa1e9d49e6f005868d53ce26115cf102750d`, `32,891,809,632` B, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`).
- **DFlash2 Drafter & Tokenizer**: [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) (rev `4f5b1a03cd9d3d27ea3d81ef5b4161d2bd092def`).
- **Specialized Engine**: `engines/blackwell_q4km/blackwell_q4km` (CUDA `sm_120a` + CPU AVX-VNNI hybrid runtime).
- **Frozen Comparison Baseline**: `engines/baselines/llama-server-sm120/llama-server` (read-only comparison binary; no further `llama.cpp` development).

## Strict Operational Caps

- **Context / Max Generation**: `131,072` tokens / `16,384` tokens.
- **CPU Threads**: `BW_CPU_THREADS <= 12` (enforced by default in `scripts/common.sh`, `scripts/launch.sh`, and `scripts/bench_protocol_v2.py`).
- **Peak VRAM**: `<= 70%` of `16,303 MiB` (`<= 11,412 MiB` global, default `BW_VRAM_CAP_MB=9200`, verified via continuous 50 ms `nvidia-smi` polling during generation).
- **GPU Utilization / Usage**: `<= 70%` target operational envelope.
- **Host RAM (Hard Limit)**: `<= 15 GiB` (`<= 15,360 MiB`, default `BW_RAM_CAP_MB=15360`, hard-clamped in engine, `scripts/launch.sh`, and `scripts/bench_protocol_v2.py`; actual Wave 65 RSS `14.37 GiB`).

## Required Local Weights

Place or pack the pinned artifacts under `models/` (not committed to git; see `benchmarks/model-pin-manifest.json`):

| Path | Role |
| :--- | :--- |
| `models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` | Pinned source GGUF (PLE + `llama-server` baseline) |
| `models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq` | Packed Q4_K_M target for `blackwell_q4km` |
| `models/DFlash2/dflash2_q4.q4iq` | Packed DFlash2 drafter |
| `models/DFlash2/tokenizer-compat/` | Tokenizer files |

## Build `blackwell_q4km`

```bash
cd engines/blackwell_q4km
make
```

## Launch the OpenAI-Compatible HTTP/SSE Server

Single-user persistent mode (`--serve-stdin`, `<= 70%` VRAM, `<= 12` CPU cores):

```bash
PORT=8080 BW_VRAM_CAP_MB=9200 BW_CPU_THREADS=12 BW_RAM_CAP_MB=15360 bash scripts/launch.sh
```

Concurrent multi-user batching (`--serve-batch --max-slots 10`):

```bash
PORT=8080 MAX_SLOTS=10 BW_VRAM_CAP_MB=9200 BW_CPU_THREADS=12 BW_RAM_CAP_MB=15360 bash scripts/launch.sh
```

## Run Benchmark Protocol v2.1

Full Protocol v2.1 suite + greedy parity + capped `8K–124K` and `112K→16K` occupied sweep:

```bash
/opt/miniforge/envs/ocr/bin/python3.12 scripts/bench_protocol_v2.py \
  --backend blackwell \
  --mode dflash2 \
  --vram-cap-mb 9200 \
  --ram-cap-mb 15360 \
  --cpu-threads 12 \
  --trials 3 \
  --occupied-sweep \
  --out benchmarks/wave63_protocol_v2_capped.json
```

Matched `llama.cpp` comparison on identical prompts, output lengths, and `12` CPU threads:

```bash
/opt/miniforge/envs/ocr/bin/python3.12 scripts/bench_protocol_v2.py \
  --backend llama \
  --cpu-threads 12 \
  --llama-cpu-moe 26 \
  --trials 3 \
  --select RUST_1K,CODE_1K,CODE_EDIT_1K,VERBATIM_EDIT,TOOL_CALLING \
  --out benchmarks/wave63_llama_matched.json
```
