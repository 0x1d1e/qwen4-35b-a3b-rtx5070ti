# Benchmark Protocol v2.1 (`Qwen4-35B-A3B-Cyber-Q4_K_M`)

## Frozen Scope & Strict Caps

- **Model**: `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`cyber_q4km.q4iq` + PLE GGUF).
- **Context / Max Gen**: `131,072` tokens / `16,384` tokens.
- **Hard Caps**: `<= 12` CPU cores (`BW_CPU_THREADS <= 12`), `<= 70%` continuous 50 ms global peak VRAM (`<= 11,412 MiB`, default `BW_VRAM_CAP_MB=9200`), `<= 70%` GPU usage, and `<= 15 GiB` (`<= 15,360 MiB`) host RAM (`BW_RAM_CAP_MB=15360`, verified via `cap_ram_15g_pass`).
- **CPU Core Cap**: `BW_CPU_THREADS <= 12` (hard-enforced by `scripts/bench_protocol_v2.py`).
- **Peak VRAM Cap**: `<= 70%` of `16,303 MiB` (`<= 11,412 MiB`), measured via **continuous 50 ms background `nvidia-smi` polling** during generation (`vram_peak_mib`, `vram_peak_pct`), never post-generation snapshots alone.
- **Usage Telemetry**: Continuous peak & mean GPU utilization (`gpu_util_peak_pct`, `gpu_util_mean_pct`), memory utilization, power, temperature, RSS, and post-load storage read delta (`storage_read_delta_bytes == 0` required).

## Workloads & Gates

| Workload | Category | `requested_max_new` | Trials | Gate / Verification |
| :--- | :--- | :---: | :---: | :--- |
| `RUST_1K` | short | 1,024 | 3 | Median + Q25/Q75/IQR + greedy parity (256 tok) |
| `CODE_1K` | short | 1,024 | 3 | Median + Q25/Q75/IQR |
| `CODE_EDIT_1K` | short | 1,024 | 3 | Median + Q25/Q75/IQR |
| `VERBATIM_EDIT` | short | 1,024 | 3 | Median + Q25/Q75/IQR |
| `CYBER_AUDIT_1K` | short | 1,024 | 3 | Median + Q25/Q75/IQR |
| `SUSTAINED_2K` | sustained | 2,048 | 1 | Actual `gen_tokens` recorded |
| `REASONING_4K` | reasoning | 4,096 | 1 | `<think>` enabled, actual `gen_tokens` recorded |
| `TOOL_CALLING` | tool | 512 | 1 | Strict gate: JSON + count==3 + exact names (`read_file`, `run_cmd`, `patch_file`) + arg schemas + safe repo exec check + full greedy parity |
| `SUSTAINED_16K` | longgen | 16,384 | 1 | Actual `gen_tokens` recorded alongside `requested_max_new` |
| `AGENTIC_REAL` | multi-turn | 512/turn | 3 turns | Executes real read-only repo commands (`grep`, `sed`, `git log`, `py_compile`, `launch.sh --help`) between turns |
| `occ_8k..124k` + `occ_112k_gen_16k` | occupied sweep | 128 / 16,384 | 1 | Unique needle-in-a-haystack verification + continuous peak VRAM/util |

## Cross-Engine Comparison Rule

`llama-server-sm120` comparisons MUST use `--backend llama` inside `scripts/bench_protocol_v2.py` with identical prompts, identical `max_tokens`, `temperature=0, top_k=1`, `-t 12`, and the same 50 ms continuous peak VRAM sampler.
