# Benchmark Protocol v2.1

Runner: `scripts/bench_protocol_v2.py`.

## Hard Caps & Defaults

| Parameter | Default / Limit | Verification |
| :--- | :--- | :--- |
| Model | `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`cyber_q4km.q4iq` + PLE) | Pinned SHA-256 |
| Context / Max Gen | `131,072` / `16,384` tokens | Fixed |
| CPU Threads | `BW_CPU_THREADS=12` (`<= 12` enforced) | `8P + 4E` physical cores |
| Peak VRAM | `<= 70%` (`<= 11,412 MiB` / `16,303 MiB`), `BW_VRAM_CAP_MB=10850` | 50 ms background `nvidia-smi` polling (`cap_vram_70_pass`) |
| Mean GPU Util | `<= 70%` | 50 ms background polling (`gpu_util_mean_pct`) |
| Host RAM | `<= 15 GiB` (`<= 15,360 MiB`), `BW_RAM_CAP_MB=15360` | Process tree + OS page-cache delta (`cap_ram_peak_15g_pass`) |
| Speculative Parity | `0-DIFF` (`nospec` vs `dflash2`, `BW_GPU_COLD_PCT=0`) | Exact token match on `RUST_1K` (256 tok) + `TOOL_CALLING` (full) |

*Note on storage telemetry*: On-demand `O_DIRECT` PLE/embed reads stream active token rows directly from NVMe (`storage_read_delta_bytes > 0`) while keeping OS page-cache growth near zero (`<= 0.1 MiB`), enabling the `<= 15 GiB` RAM cap.

## Workloads & Gates

| Workload | `max_new` | Trials | Gate |
| :--- | :---: | :---: | :--- |
| `RUST_1K` | 1,024 | 3 | Median, Q25/Q75/IQR, 256-tok 0-DIFF parity |
| `CODE_1K` | 1,024 | 3 | Median, Q25/Q75/IQR |
| `CODE_EDIT_1K` | 1,024 | 3 | Median, Q25/Q75/IQR |
| `VERBATIM_EDIT` | 1,024 | 3 | Median, Q25/Q75/IQR |
| `CYBER_AUDIT_1K` | 1,024 | 3 | Median, Q25/Q75/IQR |
| `SUSTAINED_2K` | 2,048 | 1 | Actual `gen_tokens` recorded |
| `REASONING_4K` | 4,096 | 1 | `<think>` enabled, actual `gen_tokens` recorded |
| `TOOL_CALLING` | 512 | 1 | 5/5 strict gate (valid JSON, 3 calls, exact names `read_file`/`run_cmd`/`patch_file`, arg schema, safe exec) + full 0-DIFF parity |
| `SUSTAINED_16K` | 16,384 | 1 | Actual `gen_tokens` + SSD read bytes recorded |
| `AGENTIC_REAL` | 512/turn | 3 turns | Real read-only repo commands executed between turns |
| `occ_8k..124k`, `occ_112k_gen_16k` | 128 / 16,384 | 1 | Unique needle retrieval (`6/6 PASS`) + continuous peak VRAM/RAM |

## Cross-Engine Fairness

Baseline `llama-server-sm120` runs must execute inside `scripts/bench_protocol_v2.py --backend llama` with identical prompts, `max_tokens`, `temperature=0, top_k=1`, `-t 12`, and the same 50 ms VRAM sampler.
