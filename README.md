# Qwen4-35B-A3B-Cyber-Q4_K_M on RTX 5070 Ti (Blackwell SM 12.0a)

Hardware-specialized Blackwell (`sm_120a`) + Intel AVX-VNNI hybrid inference engine targeting **`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` (`Q4_K_M`)** exclusively on a single 16 GB RTX 5070 Ti (`16,303 MiB`, 896 GB/s GDDR7, 48 MiB L2) + Core i7-14700F (28T, AVX-VNNI) + 47 GiB DDR5.

## Frozen Contract

- **Exclusive Model**: [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, rev `2632aa1e9d49e6f005868d53ce26115cf102750d`, `32,891,809,632` B, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`). No lower-quant fallback.
- **Frozen Context / Max Gen**: `131,072` tokens / `16,384` tokens (`256K` retired; historical Waves 1–54 preserved in `benchmarks/` and [docs/report.md](docs/report.md)).
- **Hard Operational Caps (Permanent)**: `BW_CPU_THREADS <= 12` (P-core pinned), continuous 50 ms peak VRAM **`<= 70%`** (`<= 11,412 MiB` global -> `BW_VRAM_CAP_MB=9200` default), GPU usage **`<= 70%`**, and host RAM **`<= 15 GiB` (`<= 15,360 MiB`, `BW_RAM_CAP_MB=15360`)** to keep Windows video editing headroom free.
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

## Wave 63–64: Audit Fixes, Strict <=70% Peak VRAM / <=12-Core Cap & Heterogeneous Cold-Expert Engine

- **Launch & Protocol v2.1 Audit Fixes**: Repaired `scripts/launch.sh` / `serve_q4km.py` CLI alignment (live `/v1/models` + `/v1/chat/completions` verified), added 50 ms continuous background `nvidia-smi` peak VRAM/utilization polling, actual `gen_tokens` recording, Q25/Q75/IQR stats, mandatory greedy parity checks, real repo commands in `AGENTIC_REAL`, strict 5-check `TOOL_CALLING` schema+exec gate, capped `8K–124K` occupied needle sweep (`5/5 PASS`), matched apples-to-apples `llama-server-sm120` runs, and purged retired-quant/script refs from `docs/reproduce.md` and `docs/benchmark-protocol.md`.
- **Wave 64 Heterogeneous Cold-Expert Engine** (`engines/blackwell_q4km/csrc/cpu_cold_moe.hpp`, `engine_iq.cu`): Replaced OpenMP (120 barriers/step) with a persistent 12-thread P-core pinned AVX-VNNI worker pool (fused per-group L1-resident path = 40 barriers/step, 0 E-cores), added zero-GPU-overhead CPU-side decaying-LFU online expert residency (`rebalance_experts_online` every 64 steps), and LoopMax-inspired confidence-adaptive DFlash2 speculative depth (`T in {3,4,6,8}`).

| Workload | `llama-server` 12T (75.7% peak VRAM) | Wave 63B 12T (`10800` cap) | Wave 64 12T (`10800` cap, 72.6–75.9% global peak) | Wave 64 12T Strict <=70% (`9200` cap, **64.5–65.9% global peak**) |
| :--- | :---: | :---: | :---: | :---: |
| `RUST_1K` (1,024 tok) | 41.6 tok/s | 66.1 tok/s | 71.0 tok/s (T2 76.9) | **61.9 tok/s** (T2 66.5, IQR 9.6, 65.9% peak) |
| `CODE_1K` (1,024 tok) | 42.1 tok/s | 74.4 tok/s | **92.0 tok/s** (T3 **102.6**) | **76.6 tok/s** (IQR 2.9, 64.7% peak) |
| `CODE_EDIT_1K` (1,024 tok) | 42.2 tok/s | 69.1 tok/s | 69.2 tok/s (T2 88.8) | — |
| `VERBATIM_EDIT` (893 tok) | 42.6 tok/s | 73.2 tok/s | **95.2 tok/s** (T3 **134.9**, acc 7.51) | **107.9 tok/s** (T3 **124.4**, acc 7.45, 64.9% peak) |
| `CYBER_AUDIT_1K` (1,024 tok) | — | 49.3 tok/s | **62.6 tok/s** (+27.0%) | — |
| `SUSTAINED_2K` (2,048 tok) | — | 69.8 tok/s | **74.4 tok/s** | — |
| `REASONING_4K` (4,096 tok) | — | 46.0 tok/s | **71.0 tok/s** (+54.3%) | — |
| `TOOL_CALLING` (strict 5/5 gate) | 42.7 tok/s (PASS) | 70.3 tok/s (PASS) | 47.1 tok/s (PASS) | **50.8 tok/s** (5/5 PASS, 65.0% peak) |
| `AGENTIC_REAL` (3 real repo turns) | — | 51.2→49.0→48.9 | **62.4→74.7→85.9** (+75.7% T3) | **55.8→53.8→56.9** (64.5% peak) |
| `occ_8k..124k` (5/5 needle PASS) | — | 886.9–892.6 pf / 42.0–49.1 dec | — | — |

## Wave 65: Permanent <= 15 GiB Host RAM Hard Limit + Idle-Slab Decode Expert Cache

Receipt: [`benchmarks/wave65_strict_ram15g.json`](benchmarks/wave65_strict_ram15g.json) (`BW_VRAM_CAP_MB=9200`, `BW_CPU_THREADS=12`, `BW_RAM_CAP_MB=15360`).

- **Host RAM Cut (`26.05 GiB` -> `14.37 GiB`, `-11.68 GiB`)**: Replaced `10.73 GiB` pinned `PLE IQ4_NL` UVA and `0.95 GiB` pinned `embed_tokens` BF16 UVA with 12-thread parallel on-demand `pread()` + lock-free `20 MiB` PLE / `16 MiB` embed hot caches + periodic `POSIX_FADV_DONTNEED` + `malloc_trim(0)`. Hard-clamped `BW_RAM_CAP_MB <= 15360` in engine, `launch.sh`, `common.sh`, and `bench_protocol_v2.py`.
- **Zero-Extra-VRAM Idle-Slab Decode Cache**: Repurposed the idle `369.6 MiB` `d_exp_stage` prefill slab during decode (`B <= 16`) as a dynamic hot-expert GDDR7 cache (~215 extra hot experts at `0 MiB` extra VRAM).

| Workload | Wave 64 Strict-70 (`26.05 GiB` RSS) | **Wave 65 Triple-Cap (`14.37 GiB` RSS, `65.4%` Peak VRAM, `12T`)** | Trials / IQR | Caps (`VRAM<=70%` / `RAM<=15G`) |
| :--- | :---: | :---: | :---: | :---: |
| `RUST_1K` (1,024 tok) | 61.9 tok/s | **57.2 tok/s** (peak **106.7**) | `[106.7, 50.0, 57.2]` / IQR `28.35` | PASS / PASS (`14,713.9 MiB`) |
| `CODE_1K` (1,024 tok) | 76.6 tok/s | **64.7 tok/s** (peak **135.2**) | `[64.7, 135.2, 61.9]` / IQR `36.65` | PASS / PASS (`14,713.9 MiB`) |
| `VERBATIM_EDIT` (893 tok) | 107.9 tok/s | **134.4 tok/s** (+24.6%, peak **153.7**, acc `7.51`) | `[97.0, 134.4, 153.7]` / IQR `28.35` | PASS / PASS (`14,716.6 MiB`) |
| `TOOL_CALLING` (300 tok) | 50.8 tok/s (5/5) | **50.3 tok/s** (**5/5 fidelity PASS**) | `[50.3]` | PASS / PASS (`14,716.6 MiB`) |
| `AGENTIC_REAL` (3 real repo ops) | 55.8→53.8→56.9 | **48.5→51.8→46.7 tok/s** (3/3 exit 0) | 3 turns | PASS / PASS (`14,717.0 MiB`) |

*Greedy parity note (`nospec vs dflash2`)*: Reported honestly as `passed: false` in `wave65_strict_ram15g.json` (`RUST_1K` `first_diff_idx=0` from staged INT8-TC prefill vs `B<=16`; `TOOL_CALLING` matched `180/403` before FP32 tie-break divergence).

## Wave 66: 0-DIFF Speculative Parity, `O_DIRECT` Zero-Page-Cache I/O, KV Validation & 100% Critical-Path Profiler

Receipt: [`benchmarks/wave66_parity_odirect.json`](benchmarks/wave66_parity_odirect.json) (`BW_VRAM_CAP_MB=9200`, `BW_CPU_THREADS=12`, `BW_RAM_CAP_MB=15360`).

- **0-DIFF Speculative Parity (`passed: true`)**: Fixed `d_hc_part4` overflow (`max(max_verify_T, 64)`), restored `exact_path = (is_verify || B <= 64)`, eliminated stale `d_q8_2048` reads on `!need_dense_q8`, aligned `cpu_cold_moe.hpp` `quantize_f32_512_to_q8` scales to FP16, and added `FREEZE_RESIDENCY` to `--serve-stdin` -> **`RUST_1K` `256/256` 0-DIFF** & **`TOOL_CALLING` `378/378` 0-DIFF**.
- **`O_DIRECT` + Process-Tree/Page-Cache RAM Cap**: Upgraded on-demand PLE & embed reads to `O_DIRECT` (`pc_delta = +0.1 MiB`), and upgraded `bench_protocol_v2.py` to enforce `<= 15,360 MiB` across the entire process tree + system page-cache delta (`14,801.8–14,808.0 MiB` / `14.46 GiB`, 5/5 PASS).
- **100% Critical-Path Profiler (`BW_PROFILE_LAYERS=1`)**: At `B=4` (`cold_exp = 43.6%`), `cold_avx = 16.56 ms` (36.0%), `attn = 11.26 ms` (24.4%), `cold_d2h + cold_h2d = 7.71 ms` (16.7%), `router = 5.06 ms` (11.0%), `comb = 1.85 ms`, `ple = 1.57 ms`, `embed = 1.14 ms`, `lm = 0.89 ms`.
- **KV Fidelity (`max_seq=8192`, frozen)**: `VERBATIM_EDIT` `128/128` 0-DIFF across `BF16 == INT8 == INT4`; `INT4` matched `INT8` at every first-diff point on `RUST_1K`, `CODE_1K`, and `TOOL_CALLING`.

| Workload | Wave 66 Triple-Cap (`14.46 GiB` Tree+PC, `68.0%` Peak VRAM, `12T`) | IQR | Parity / Gate |
| :--- | :---: | :---: | :---: |
| `RUST_1K` (1,024 tok) | **61.3 tok/s** (`[51.7, 61.3, 65.4]`) | `6.85` | **256/256 0-DIFF** |
| `CODE_1K` (1,024 tok) | **71.4 tok/s** (`[63.8, 71.4, 73.2]`) | `4.70` | PASS |
| `VERBATIM_EDIT` (893 tok) | **116.0 tok/s** (`[91.3, 116.0, 136.2]`, acc `7.45`) | `22.45` | PASS |
| `TOOL_CALLING` (369 tok) | **55.4 tok/s** | — | **378/378 0-DIFF & 5/5 PASS** |
| `AGENTIC_REAL` (3 turns) | **51.5 → 54.1 → 54.5 tok/s** | — | **3/3 exit 0** |

### Wave 67C — Bottleneck Crushing (2-Row Zero-Spill AVX-VNNI + Early D2H + Per-Layer Mapped Scatter + Cost-Aware Residency + Expanded O_DIRECT Caches)

- **Benchmark receipt**: [`benchmarks/wave67_bottlenecks_crushed.json`](benchmarks/wave67_bottlenecks_crushed.json) (`12T`, `BW_VRAM_CAP_MB=9200`, `BW_RAM_CAP_MB=15360`, `131,072` ctx, `INT4` KV).
- **Optimizations**:
  - `cpu_dot_q4k_2rows_fast` 2-row zero-spill FP32-FMA AVX-VNNI Q4_K microkernel unified across all worker modes (`mode 0/1/2` -> 100% bit-identical greedy parity).
  - Early async `d_q8_2048` D2H overlapped behind shared-expert + router; per-layer `cudaHostAllocMapped` `h_cold_dst_idx[NUM_LAYERS][128]` eliminating 40 H2D `cudaMemcpyAsync` calls/step without cross-layer races.
  - Cost-aware unique-expert miss accounting (`step_seen`) + `populate_stage_decode_cache()` before histogram decay.
  - Expanded `O_DIRECT` hot caches (`160 MiB` PLE + `64 MiB` embed), cutting `embed + ple` latency from `5.76 ms` to `3.93–4.51 ms` while staying strictly `<= 14.56 GiB` total process-tree RAM (`<= 15.00 GiB` hard limit).
- **Verified Results (10/10 Hard Caps PASS + 0-DIFF Parity PASS)**:
  - **Greedy Parity (`nospec vs dflash2`)**: **PASS (0-DIFF)** — `RUST_1K` `256/256`, `TOOL_CALLING` `379/379` (`first_diff_idx: None`).
  - **Caps**: Host RAM `14,904.3–14,910.9 MiB` (`14.56 GiB` <= `15 GiB`), 50 ms Peak VRAM `11,014–11,265 MiB` (`67.6–69.1%` <= `70%`), Mean GPU Util `29.7–40.5%` (<= `70%`), CPU `12T` (<= `12`).
  - **`AGENTIC_REAL` (3 real repo ops, 3/3 exit 0)**: **`59.9 -> 61.6 -> 73.2 tok/s`** (**+13.9% to +34.3%** vs Wave 66 `51.5 -> 54.1 -> 54.5 tok/s`).
  - **`VERBATIM_EDIT`**: **`121.1 tok/s`** median (`[100.3, 121.1, 139.6]`, `acc=7.39`, **+4.4%** vs Wave 66 `116.0 tok/s`).
  - **`CODE_EDIT_1K`**: **`73.3 tok/s`** median (peak **`95.5 tok/s`**, `acc=4.07`).
  - **`SUSTAINED_2K` (2,048 tok)**: **`71.0 tok/s`** (`acc=3.42`).
  - **`REASONING_4K` (4,096 tok)**: **`66.3 tok/s`** (`acc=3.34`).
  - **`SUSTAINED_16K` (8,082 tok)**: **`59.5 tok/s`** (`acc=2.98`, `14.56 GiB` RAM, `69.1%` peak VRAM).
  - **`RUST_1K` / `CODE_1K` / `CYBER_AUDIT_1K`**: **`61.0`** (`[53.8, 65.6, 61.0]`) / **`65.9`** (`[63.6, 65.9, 71.1]`) / **`55.9 tok/s`**; **`TOOL_CALLING`**: **`46.7 tok/s`** (**5/5 fidelity gate PASS**).

### Wave 68 — Bandwidth-Optimal 5-Tier Adaptive Speculation & Cold-MoE Hybrid Guard

- **Benchmark receipt**: [`benchmarks/wave68_adaptive_spec.json`](benchmarks/wave68_adaptive_spec.json) (`12T`, `BW_VRAM_CAP_MB=9200`, `BW_RAM_CAP_MB=15360`, `131,072` ctx, `INT4` KV).
- **Optimizations**:
  - 5-tier bandwidth-optimal adaptive DFlash2 verify depth (`cur_df_T` in `{3, 4, 5, 6, 8}`, cold-starting at `5` instead of `8`) to minimize DDR5 `cold_avx` reads on low-accept steps while ramping smoothly to `8` on high-accept code/edit runs.
  - Capped `hybrid` prompt-lookup window at `T <= 16` under `use_cpu_cold_moe` so it never falls off the cliff into slow `T >= 32` PCIe cold-expert streaming; added opt-in `BW_VERBATIM_NGRAM=1` (`best_ctx >= 6`, `T = 16`, 4-step cooldown) for pure copy-paste workloads.
  - Hardened `scripts/bench_protocol_v2.py` to always close and unlink `bw_err_*.log` tempfiles on exit.
- **Verified Results (6/6 Hard Caps PASS + 0-DIFF Parity PASS)**:
  - **Greedy Parity (`nospec vs dflash2`)**: **PASS (0-DIFF)** — `RUST_1K` `256/256`, `TOOL_CALLING` `379/379` (`first_diff_idx: None`).
  - **Caps**: Host RAM `14,904.4–14,911.9 MiB` (`14.56 GiB` <= `15 GiB`), 50 ms Peak VRAM `11,077–11,111 MiB` (`67.9–68.2%` <= `70%`), Mean GPU Util `29.9–38.7%` (<= `70%`), CPU `12T` (<= `12`).
  - **`VERBATIM_EDIT`**: **`124.7 tok/s`** median, **`145.3 tok/s`** peak (`[99.5, 124.7, 145.3]`, `acc=7.45`, **+7.5%** vs Wave 66).
  - **`TOOL_CALLING`**: **`61.9 tok/s`** (`acc=3.66`, **+32.5%** vs Wave 67C / **+11.7%** vs Wave 66, **5/5 fidelity gate PASS**).
  - **`CODE_1K` / `RUST_1K` / `CODE_EDIT_1K`**: **`68.9`** (peak `74.4`) / **`62.6`** (peak `69.0`) / **`69.4 tok/s`** (peak `94.0`).
  - **`AGENTIC_REAL` (3 real repo ops, 3/3 exit 0)**: **`50.3 -> 59.8 -> 60.7 tok/s`** (prefill `452.9 -> 670.4 -> 738.5 tok/s`).

### Wave 69–70: Hardware DDR5 Roofline, Residency V2 & Parametric Latency-Aware Speculation (`benchmarks/wave70_residency_v2_latency_spec.json`)
- **Measured Physical 12-P-Core DDR5 Read Bandwidth**: **`79.76 GB/s`** (`74.28 GiB/s` over 4.29 GB AVX2 streaming read), disproving the earlier 45 GB/s estimate (Q4_K CPU cold-MoE runs at ~52% of raw physical DRAM read ceiling).
- **Zero-Sync Per-Depth Roofline (`BW_PROFILE_ROOFLINE=1`)**: Tracks exact `uniq_exp` (`n_cg`), `cold_MB/step`, `cold_MB/tok`, `cold_assign%`, `ms/step`, and `TPS(B)` per verify depth `B=1..16`.
- **Residency V2**: Short-term EWMA (`h_exp_short`) + pre-allocated 2 MiB pinned `h_swap_bounce` + utility-hysteresis promotion + **incremental delta `update_stage_decode_cache_incremental()`** (updates only evicted slots instead of recopying all ~363 MiB). Cuts unique cold traffic **-57.3%** (`360.5 -> 153.9 MiB/tok`, `cold_assign 55–60% -> 21.6–23.6%`).
- **Parametric Latency-Aware Speculation (`T* = argmax E[A_T]/E[L_T]`)**: Right-censored geometric match probability `p_ema` + online affine latency model `L(T) = lat_base + lat_slope*(T-1)` across `T in {3,4,5,6,8}`.
- **Hard-Cap & Correctness Upgrades**: Checked `sched_setaffinity` return code with cpuset fallback (`cpu_cold_moe.hpp`), continuous 50 ms peak process-tree RAM sampling (`ram_peak_mib` in `bench_protocol_v2.py`), and `vram_cap_mb=9100` for strict `<70%` global VRAM headroom.
- **Verified Protocol v2 Results (0-DIFF Parity PASS `RUST_1K 256/256`, `TOOL_CALLING 407/407`, 7/7 Peak VRAM `68.1–68.2% <= 70%`, 7/7 Continuous 50 ms Peak RAM `14.66–14.67 GiB <= 15 GiB`, Mean GPU Util `30.4–43.8%`)**:
  - `VERBATIM_EDIT`: **`150.8 tok/s`** median (**`166.5` peak**, **+20.9%** vs Wave 68 `124.7`, `avg_accept=7.51`)
  - `AGENTIC_REAL`: Turn 1 **`56.7`** (+12.7%), Turn 2 **`61.6`** (+3.0%), Turn 3 **`56.7`** tok/s
  - `CODE_EDIT_1K`: **`65.2 tok/s`** (`77.1` peak, `avg_accept=3.79`), `CODE_1K`: **`63.6 tok/s`** (`avg_accept=3.23`), `TOOL_CALLING`: **`61.1 tok/s`** (5/5 fidelity PASS), `CYBER_AUDIT_1K`: **`59.4 tok/s`**, `RUST_1K`: **`55.9 tok/s`** (IQR `1.7`)

### Wave 71: Cross-Layer Batched Async Residency, Hybrid GPU Cold-MoE & Full 8K–124K Occupied Sweep (`benchmarks/wave71_async_residency_occupied.json`)
- **Wave 71A Cross-Layer Batched Async Residency**: Global top-8 utility swap allocation across all 40 layers with a 16 MiB (8-slot) pinned bounce pool, single D2H batch sync, CPU `memcpy` overlapped with async H2D, and `cudaStreamWaitEvent` (`swap_done_evt`) on compute stream.
- **Wave 71B RAM & WDDM Coexistence Tuning**: Reduced `PLE_CACHE_BITS` (`21 -> 18`, 20 MiB) and `EMB_CACHE_BITS` (`14 -> 12`, 16 MiB) saving **188 MiB** host RAM, enabling `--vram-cap-mb 8650` + `BW_GPU_COLD_PCT=15` to pass `<= 15 GiB` 50 ms peak RAM (`15,283–15,356.5 MiB`) even with ~3.76 GiB Windows WDDM active.
- **Verified 8K–124K Occupied-Context Needle-in-a-Haystack Sweep (5/5 `needle_pass=True`, 5/5 `vram_peak_pct=67.9% <= 70%`, 5/5 `ram_peak_mib <= 15,360 MiB`)**:
  - `occ_8k` (`8,192` ctx): **`772.1` pf / `38.1` dec tok/s**, `15,310.3 MiB` peak RAM
  - `occ_32k` (`32,768` ctx): **`770.6` pf / `41.7` dec tok/s**, `15,311.6 MiB` peak RAM
  - `occ_64k` (`65,536` ctx): **`772.3` pf / `39.8` dec tok/s**, `15,313.7 MiB` peak RAM
  - `occ_96k` (`98,304` ctx): **`771.2` pf / `43.3` dec tok/s**, `15,351.5 MiB` peak RAM
  - `occ_124k` (`126,976` ctx): **`771.3` pf / `40.5` dec tok/s**, `15,356.5 MiB` peak RAM
- **Short-Context Protocol v2 (`0-DIFF` Parity PASS `RUST_1K 256/256`, `TOOL_CALLING 382/382`, Tool Calling 5/5 PASS)**:
  - `VERBATIM_EDIT`: `103.6 tok/s`, `TOOL_CALLING`: **`61.4 tok/s`**, `CODE_1K`: `60.7 tok/s` (`avg_accept=3.40`), `CODE_EDIT_1K`: `59.3 tok/s`, `AGENTIC_REAL`: `52.2 -> 54.0 -> 59.3 tok/s`, `RUST_1K`: `51.4 tok/s` (note: one WDDM burst touched `70.3%` on `RUST_1K` at `8650`, while `6/7` workloads + `5/5` occupied sweep stayed `67.9–69.9%`).

### Wave 72: `T_GRID={4,5,6,8}` Latency-Optimal Speculation & Full 16,384-Token `SUSTAINED_16K` Verification (`benchmarks/wave72_sustained16k_spec.json`)
- **Speculative Grid Tuning (`T_GRID={4,5,6,8}`, start `B=8`)**: Dropped sub-optimal `B=3` (which rooflines showed at `44–47 TPS` vs `63–66 TPS` at `B=8`).
- **Verified Results (`0-DIFF` Parity PASS `RUST_1K 256/256`, `TOOL_CALLING 382/382`, `BW_VRAM_CAP_MB=8650`, `BW_GPU_COLD_PCT=15`)**:
  - `TOOL_CALLING`: **`64.2 tok/s`** (`avg_accept=4.15`, **5/5 fidelity PASS**, `68.3%` VRAM, `15,284.9 MiB` peak RAM)
  - `VERBATIM_EDIT`: `96.6 tok/s` (`avg_accept=7.39`, `68.3%` VRAM, `15,284.7 MiB` peak RAM)
  - `SUSTAINED_16K` (**full `16,384 / 16,384` tokens**, vs Wave 67's 8,082): **`56.6 tok/s`** (`avg_accept=3.54`, `124.0` pf tok/s) — **Honest Cap Breach**: touching all cold experts in `h_exp_uva` across 16K tokens faulted `rss_mib` to **`16,047.0 MiB`** (`ram_peak_mib: 16,920.2 MiB`) and one WDDM burst hit **`70.6%`** VRAM (`11,506 MiB`, `vram_post_mib: 11,108 MiB` / `68.1%`).
- **Next Bottleneck Identified (Wave 73)**: With ~3.66 GiB Windows WDDM active, `22.5 GiB` of Q4_K_M weights cannot fit in `7.65 GiB` VRAM + `15.0 GiB` RAM at 100% cold-expert page residency; **Wave 73** must move coldest experts to NVMe `O_DIRECT` / compressed host tier to lock sustained 16K RSS `<= 12–14 GiB`.

### Wave 73: Tier-4 NVMe `O_DIRECT` Cold-Expert Offload — Full `SUSTAINED_16K` Cap Compliance (`benchmarks/wave73_nvme_cold_tier.json`)
- **Tier-4 NVMe `O_DIRECT` Cold-Expert Partition (`BW_NVME_COLD_PCT=13`)**: Offloads the coldest 13% (`1,331 / 10,240` experts, `~2.25 GiB`) out of `h_exp_uva` onto `O_DIRECT` reads from `cyber_q4km.q4iq`, backed by a `512`-slot (`864 MiB`, 4-way set-associative across 128 sets) 4096-aligned RAM cache (`get_nvme_cold_expert()`), yielding **`~-1.38 GiB`** net host RAM with zero page-cache growth.
- **Exact-Path Prefill Staging Fix**: Routed `16 < B <= 64` `exact_path` prefill through `d_exp_stage` (`d_exp_ptrs_staged`) with `ev_moe_done` sync so `is_nvme` experts never dereference null `d_exp_ptrs` during medium-prompt prefill.
- **Verified Results (100% Hard Caps PASS Across All Workloads + `SUSTAINED_16K`, `BW_VRAM_CAP_MB=8200`, `BW_RAM_CAP_MB=15360`, `BW_CPU_THREADS=12`)**:
  - **Greedy Parity (`nospec vs dflash2`)**: **PASS (0-DIFF)** — `RUST_1K` `256/256`, `TOOL_CALLING` `402/402` (`first_diff_idx: None`).
  - **Continuous 50 ms Caps**: Peak RAM **`14,347.6–14,477.4 MiB`** (`14.01–14.14 GiB` `<= 15,360 MiB`, **`-2,442.8 MiB` peak reduction** vs Wave 72 `16,920.2 MiB`), Peak VRAM **`65.3–66.9%`** (`10,654–10,907 MiB <= 70%`), Mean GPU Util **`20.6–24.3%`** (`<= 70%`).
  - **`SUSTAINED_16K` (`14,579` tokens to EOS)**: **`50.1 tok/s`** (`avg_accept=3.61`, `14,477.4 MiB` peak RAM, `66.9%` peak VRAM).
  - **`VERBATIM_EDIT`**: **`88.7 tok/s`** (`212.0 pf`, `avg_accept=7.39`), **`TOOL_CALLING`**: **`47.1 tok/s`** (**5/5 fidelity PASS**), **`CODE_EDIT_1K`**: **`47.0 tok/s`**, **`RUST_1K`**: **`43.0 tok/s`**, **`CODE_1K`**: **`42.7 tok/s`**.

### Wave 74: 768-Slot 6-Way NVMe `O_DIRECT` Cache + `BW_VRAM_CAP_MB=8400` Tuning (`benchmarks/wave74_nvme_768slot_vram8400.json`)
- **Cache Upgrade**: Expanded Tier-4 NVMe `O_DIRECT` cache from `512` (4-way, `864 MiB`) to **`768` slots (6-way x 128 sets, `1,296 MiB`)** and tuned `BW_VRAM_CAP_MB=8400`, cutting `SUSTAINED_16K` SSD reads by **`-56.1%`** (`50.93 GB -> 22.38 GB`).
- **Empirical Finding**: Parallelizing `O_DIRECT` `pread`s across 12 threads on WSL2 VHDX gave zero speedup (`44.1` vs `43.0` tok/s) due to VHDX queue serialization, and `Q4_K` blobs only compress `1.048x` with `zstd-1`—so increasing cache associativity/capacity within the `15 GiB` cap is the clean win.
- **Verified Results (100% Hard Caps PASS Across All Workloads + `SUSTAINED_16K`, `BW_VRAM_CAP_MB=8400`, `BW_RAM_CAP_MB=15360`, `BW_CPU_THREADS=12`)**:
  - **Greedy Parity (`nospec vs dflash2`)**: **PASS (0-DIFF)** — `RUST_1K` `256/256`, `TOOL_CALLING` `391/391` (`first_diff_idx: None`).
  - **Continuous 50 ms Caps**: Peak RAM **`14,561.7–14,607.5 MiB`** (`14.22–14.27 GiB <= 15,360 MiB`), Peak VRAM **`65.1–69.3%`** (`10,609–11,292 MiB <= 70%`), Mean GPU Util **`21.4–24.8%`** (`<= 70%`).
  - **`VERBATIM_EDIT`**: **`92.9 tok/s`** (+4.2 vs Wave 73), **`CODE_EDIT_1K`**: **`55.5 tok/s`** (**+18.1%**), **`TOOL_CALLING`**: **`53.5 tok/s`** (**+13.6%**, **5/5 PASS**), **`SUSTAINED_16K` (`15,854` tok EOS)**: **`53.3 tok/s`** (+3.2 vs Wave 73), **`CODE_1K`**: **`49.9 tok/s`** (**+16.9%**), **`RUST_1K`**: **`47.0 tok/s`** (**+9.3%**).
