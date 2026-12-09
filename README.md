# Qwen4-35B-A3B-Cyber-Q4_K_M on RTX 5070 Ti (Blackwell SM 12.0a)

Hardware-specialized Blackwell (`sm_120a`) + Intel AVX-VNNI hybrid inference engine targeting **`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` (`Q4_K_M`)** exclusively on a single 16 GB RTX 5070 Ti (`16,303 MiB`, 896 GB/s GDDR7, 48 MiB L2) + Core i7-14700F (28T, AVX-VNNI) + 47 GiB DDR5.

## Frozen Contract

- **Exclusive Model**: [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, rev `2632aa1e9d49e6f005868d53ce26115cf102750d`, `32,891,809,632` B, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`). No lower-quant fallback.
- **Frozen Context / Max Gen**: `131,072` tokens / `16,384` tokens (`256K` retired; historical Waves 1–54 preserved in `benchmarks/` and [docs/report.md](docs/report.md)).
- **VRAM Target (Protocol v2 Default)**: Keep VRAM strictly under **10–12 GiB (< 70–80% of 16,303 MiB)** via `BW_VRAM_CAP_MB` (default `11800` MiB -> `11,219 MiB` / `68.8%` actual; `10240` MiB -> `9,684 MiB` / `59.4%` actual).
- **Engine**: [`engines/blackwell_q4km/`](engines/blackwell_q4km/) — stripped single-model Blackwell `sm_120a` + AVX-VNNI fork (6.5 MB, 292 kernels, 0 register spills on Q4_K paths). `llama.cpp` dev retired; frozen baseline kept in `engines/baselines/llama-server-sm120/`.

## Verified Wave 58–61 Receipts (Identical `Qwen4-35B-A3B-Cyber-Q4_K_M`, `131,072` ctx)

| Engine / Wave | VRAM (`%` of 16,303 MiB) | `rust_1k` Decode | `code_edit_1k` Decode | `tool_calling` Decode | `occ_8k` Prefill | `occ_124k` Prefill / Decode | `112K→16K` Full Gen | Fidelity / Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `llama-server-sm120` (16L CPU offload, no draft) | 15,628 MiB (95.9%) | 58.3 tok/s | 61.2 tok/s | — | 957.0 tok/s | — | — | — |
| `blackwell_q4km` Wave 58 (Async H2D + 128b Q4_K + T=4) | 15,614 MiB (95.8%) | 51.2 tok/s | 53.6 tok/s | — | 1,460.8 tok/s | 1,484.0 / 33.9 | 57.5 tok/s | 7/7 PASS |
| **`blackwell_q4km` Wave 60 (Uncapped Hybrid GDDR7 + AVX-VNNI + T=4)** | 15,614 MiB (95.8%) | **86.5 tok/s** | **87.2 tok/s** | — | **1,523.8 tok/s** | **1,543.9 / 54.8** | **90.0 tok/s** (1,546.4 pf) | **7/7 PASS** |
| **`blackwell_q4km` Wave 61 (`BW_VRAM_CAP_MB=11800`, Default)** | **11,216 MiB (68.8%)** | **58.8 tok/s** | **65.0 tok/s** (81.1 T3) | **67.8 tok/s** | — | — | **59.5 tok/s** (`SUSTAINED_16K`) | **JSON 3/3 PASS, 0 B disk** |
| **`blackwell_q4km` Wave 61 (`BW_VRAM_CAP_MB=10240`, 10 GiB Cap)** | **9,684 MiB (59.4%)** | **45.5 tok/s** | **56.5 tok/s** | **61.9 tok/s** | *(Protocol v2)* | *(Protocol v2)* | *(Protocol v2)* | **JSON 3/3 PASS, 0 B disk** |

Receipts: [`benchmarks/wave60_blackwell_q4km_128k.json`](benchmarks/wave60_blackwell_q4km_128k.json), [`benchmarks/wave61_vram115g_quick.json`](benchmarks/wave61_vram115g_quick.json), [`benchmarks/wave61_vram10g_quick.json`](benchmarks/wave61_vram10g_quick.json), [`benchmarks/wave58_llama_q4km_baseline.json`](benchmarks/wave58_llama_q4km_baseline.json).

## Verified Wave 61 Protocol v2 Matrix (`BW_VRAM_CAP_MB=11800` -> `11,216 MiB` / `68.8%` VRAM, `0 B` Disk I/O)

Receipt: [`benchmarks/wave61_protocol_v2_115g.json`](benchmarks/wave61_protocol_v2_115g.json) (`24.07 GiB` RSS constant, `76–93 W`, `45–57 °C`).

| Workload | Trials | Max Gen | Decode Median (Trials) | Prefill | Avg Accept | Gate |
|---|---:|---:|---|---:|---:|---|
| `RUST_1K` | 3 | 1,024 | **58.8 tok/s** (`55.7 / 58.8 / 61.5`) | 154.7 tok/s | 2.77 | — |
| `CODE_1K` | 3 | 1,024 | **64.2 tok/s** (`57.5 / 64.2 / 65.0`) | 181.5 tok/s | 3.08 | — |
| `CODE_EDIT_1K` | 3 | 1,024 | **65.0 tok/s** (`61.2 / 65.0 / 81.1`) | 226.2 tok/s | 2.91 | — |
| `VERBATIM_EDIT` | 3 | 1,024 | **78.6 tok/s** (`68.5 / 78.6 / 91.7`) | 885.1 tok/s | 3.94 | — |
| `CYBER_AUDIT_1K` | 3 | 1,024 | **55.8 tok/s** (`55.8 / 54.4 / 56.5`) | 153.8 tok/s | 2.62 | — |
| `SUSTAINED_2K` | 1 | 2,048 | **63.8 tok/s** | 169.5 tok/s | 2.99 | — |
| `SUSTAINED_16K` | 1 | 16,384 | **59.5 tok/s** (45 °C, 82.2 W) | 165.9 tok/s | 2.88 | — |
| `REASONING_4K` | 1 | 4,096 | **44.6 tok/s** (`<think>` CoT) | 159.9 tok/s | 2.92 | — |
| `TOOL_CALLING` | 1 | 512 | **67.8 tok/s** | 156.6 tok/s | 3.11 | **JSON 3/3 PASS** |
| `AGENTIC_REAL` | 4 turns | 512/turn | **41.8 → 45.0 → 49.0 → 51.4 tok/s** | 130.1 → 819.7 | 2.35–2.54 | — |

## Verified Wave 62: 10-Concurrent-User Continuous Batching (`--serve-batch --max-slots 10`)

Receipt: [`benchmarks/wave62_batch10_concurrent.json`](benchmarks/wave62_batch10_concurrent.json) (`131,072` shared INT4 KV pool = `13,104` tok/slot, `24T` AVX-VNNI cold MoE, pre-unpacked FP32 scales, direct packed scatter, **32/32 0-DIFF parity**).

| Mode / VRAM Cap | VRAM Used (`%` of 15.89 GiB) | Hot Experts | Aggregate Decode | Per-User (10×) | Step Latency | Parity |
|---|---:|---:|---:|---:|---:|---|
| Wave 61 Serial Queue (`B=1` DFlash2, `11800` MiB) | 10.95 GiB (68.8%) | 3,643 | 58.8 tok/s | 5.9 tok/s | — | 0-DIFF |
| **Wave 62 Batch-10 (`BW_VRAM_CAP_MB=10240`)** | **9.88 GiB (62.2%)** | 2,718 | **118.5 tok/s** | **11.8 tok/s** | 84.40 ms | **32/32** |
| **Wave 62 Batch-10 (`BW_VRAM_CAP_MB=11800`)** | **11.40 GiB (71.7%)** | 3,643 | **156.1 tok/s** | **15.6 tok/s** | 64.06 ms | **32/32** |
| **Wave 62 Batch-10 (`BW_VRAM_CAP_MB=12288`)** | **11.88 GiB (74.8%)** | 3,932 | **199.7 tok/s** | **20.0 tok/s** | **50.08 ms** | **32/32** |

## Run & Benchmark

```bash
export QWEN4_ROOT="$PWD"
# Default 11.5 GiB VRAM-capped interactive launch (~68.8% VRAM):
./scripts/launch.sh

# Protocol v2 benchmark (default BW_VRAM_CAP_MB=11800):
/opt/miniforge/envs/torch/bin/python scripts/bench_protocol_v2.py \
  --vram-cap-mb 11800 --trials 3 --select all \
  --out benchmarks/wave61_protocol_v2_115g.json

# Full 8K..124K + 112K->16K occupied-context suite:
/opt/miniforge/envs/torch/bin/python scripts/bench_q4km_suite.py \
  --engine blackwell_q4km --kv-mode int4 --mode dflash2 --suite all \
  --out benchmarks/wave60_blackwell_q4km_128k.json
```
