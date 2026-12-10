# Benchmark Protocol v2.1

Runner: `scripts/bench_protocol_v2.py`.

## Hard Caps & Defaults

| Parameter | Default / Limit | Verification |
| :--- | :--- | :--- |
| Model | `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`cyber_q4km.q4iq` + PLE) | Pinned SHA-256 |
| Context / Max Gen | `131,072` / `16,384` tokens | Fixed |
| CPU Threads | `BW_CPU_THREADS=12` (`<= 12` physical cores) | Sysfs topology + `pthread_getaffinity_np` |
| Peak VRAM | `BW_VRAM_CAP_MB=10850` (`<= 70%` / `11,412 MiB` global) | 50 ms `nvidia-smi` polling (zero samples = FAIL) |
| Mean GPU Util | `<= 70%` (decode workloads) | 50 ms continuous polling |
| Host RAM | `BW_RAM_CAP_MB=15360` (`<= 15.0 GiB` process tree + page-cache delta) | 50 ms `/proc` polling (zero samples = FAIL) |
| Decoding | `temperature=0, top_k=1`, `BW_GPU_COLD_PCT=0`, `BW_CONF_SPEC=1`, `BW_COLD_SCHED_LPT=1`, `BW_DECODE_PLE_OVERLAP=1` | Deterministic greedy |

## Fail-Closed Release Gate

Every run evaluates `evaluate_release_gate()` and exits **nonzero** if any mandatory check fails:

1. **Mandatory 0-DIFF Parity**: Compares `nospec` vs `dflash2` token-by-token on `RUST_1K` (256 tokens) and `TOOL_CALLING` (full output) with residency frozen (`FREEZE_RESIDENCY`). Missing parity or any token divergence fails the run.
2. **Tool-Calling Fidelity (`5/5` Gate)**: Validates strict JSON syntax, exact tool count (`3`), exact tool names (`read_file`, `run_cmd`, `patch_file`), argument schema types, and sandboxed repo execution.
3. **Hard Resource Caps & Non-Empty Telemetry**: Enforces peak VRAM `<= 70%`, peak host RAM `<= 15,360 MiB`, decode mean GPU util `<= 70%`, and `samples > 0` / `ram_samples > 0`. Missing telemetry is never treated as PASS.
4. **Occupied-Context Recall (`--occupied-sweep`)**: Every needle across `8K`, `32K`, `64K`, `96K`, `124K`, and `112K→16K` must match verbatim (`6/6 PASS`).

## Workloads

- **Standard Decode Suite**: `RUST_1K` (1,024 tok, n=3), `CODE_1K` (1,024 tok, n=3), `CODE_EDIT_1K` (1,024 tok, n=3), `VERBATIM_EDIT` (893 tok, n=3), `CYBER_AUDIT_1K` (1,024 tok, n=3), `SUSTAINED_2K` (2,048 tok), `REASONING_4K` (4,096 tok), `TOOL_CALLING` (5/5 gate), `SUSTAINED_16K` (16,384 max), `AGENTIC_REAL` (3-turn real-repo workflow).
- **Occupied-Context Sweep (`--occupied-sweep`)**: `occ_8k`, `occ_32k`, `occ_64k`, `occ_96k`, `occ_124k` (128 gen + needle), plus `occ_112k_gen_16k` (114,688 prompt + up to 16,384 gen + needle).
