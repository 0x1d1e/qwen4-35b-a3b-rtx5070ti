# Qwen4-35B-A3B-Cyber (`Q4_K_M`) on RTX 5070 Ti

A single-model Blackwell (`sm_120a`) + Intel AVX-VNNI hybrid inference engine for [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`, 30.62 GiB) running inside **<= 70% VRAM**, **<= 15 GiB host RAM**, and **<= 12 CPU cores** on a Windows/WSL2 workstation (RTX 5070 Ti 16 GB + Core i7-14700F).

At Wave 109 (`c5de07c`), it reaches **252.3 tok/s peak** (`224.8` median) on verbatim code edits, **132.7–155.7 tok/s** median (**134.1–183.0** peak, `39.1–45.2 step/s`) on 1K coding/editing, **112.6 tok/s** on tool calling (`5/5` schema + execution gate), **135.7 tok/s** on 4K reasoning, and **87.9–115.3 tok/s** decode across **8K–128K occupied context** (`6/6` needle recall)—all at **0-DIFF greedy parity** under a fail-closed release gate.

## Hard Contract

| Constraint | Value | Enforcement |
| :--- | :--- | :--- |
| Model | `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`32,891,809,632` B) | Single quant; no lower-bit fallback |
| Context / Max Gen | `131,072` / `16,384` tokens | Frozen across all runs |
| Peak VRAM | `<= 70%` (`<= 11,412 MiB` of `16,303 MiB` global) | 50 ms `nvidia-smi` polling; `BW_VRAM_CAP_MB=10850` |
| Mean GPU Util | `<= 70%` (decode) | 50 ms continuous polling |
| Host RAM | `<= 15 GiB` (`<= 15,360 MiB`) | Process tree + page-cache delta; `BW_RAM_CAP_MB=15360` |
| CPU Cores | `<= 12` physical cores (sysfs-discovered, affinity-verified) | `BW_CPU_THREADS=12` |
| Fidelity & Gate | 0-DIFF greedy parity (`nospec` vs `dflash2`) | `BW_GPU_COLD_PCT=0`, `5/5` tool-calling gate, fail-closed `RELEASE_GATE` |

## Results (Wave 109 vs Matched 12-Thread `llama.cpp`)

All runs use identical prompts, `temperature=0, top_k=1`, 12 CPU threads, and 50 ms global `nvidia-smi` polling. Receipts: [`wave109_lpt_ple_overlap_n3.json`](benchmarks/wave109_lpt_ple_overlap_n3.json), [`wave63_llama_matched.json`](benchmarks/wave63_llama_matched.json).

| Workload | `llama-server-sm120` (12T, 75.8% VRAM) | `blackwell_q4km` Wave 109 (12T, 59.4% VRAM) | Speedup | Peak / Step Rate |
| :--- | :---: | :---: | :---: | :---: |
| `VERBATIM_EDIT` (893 tok, n=3) | 42.6 tok/s | **224.8 tok/s** | **5.28×** | **252.3 tok/s** (`30.2 step/s`, `acc 7.45`) |
| `CODE_EDIT_1K` (1,024 tok, n=3) | 42.2 tok/s | **155.7 tok/s** | **3.69×** | **183.0 tok/s** (`39.1 step/s`, `acc 3.98`) |
| `CODE_1K` (1,024 tok, n=3) | 42.1 tok/s | **140.5 tok/s** | **3.34×** | **150.1 tok/s** (`45.2 step/s`, `acc 3.11`) |
| `RUST_1K` (1,024 tok, n=3) | 41.6 tok/s | **132.7 tok/s** | **3.19×** | 134.1 tok/s (`43.1 step/s`, `256/256` 0-DIFF) |
| `TOOL_CALLING` (5/5 gate) | 42.7 tok/s | **112.6 tok/s** | **2.64×** | `5/5 PASS`, `411/411` 0-DIFF |
| `CYBER_AUDIT_1K` (1,024 tok, n=3) | — | **121.7 tok/s** | — | 127.3 tok/s (`42.7 step/s`, `acc 2.85`) |
| `REASONING_4K` (4,096 tok) | — | **135.7 tok/s** | — | `41.0 step/s`, `acc 3.31` |
| `SUSTAINED_16K` (5,627 tok) | — | **120.2 tok/s** | — | `39.4 step/s`, `acc 3.05`, `362.3 MB` SSD |

- **Caps (Wave 109)**: Peak VRAM **9,684 MiB (59.4%)**, Peak RAM **13.13 GiB (13,444.6 MiB)**, Mean GPU **51.2%–65.6%**, `RELEASE_GATE: PASS`.
- **131K Occupied Context Sweep** ([`wave109_occupied_sweep_128k.json`](benchmarks/wave109_occupied_sweep_128k.json)): **6/6 needle PASS** (`8K`–`124K` at **890.9–900.1 tok/s** prefill / **87.9–109.0 tok/s** decode; `112K→128K` (`114,688 → 128,060` ctx) at **898.2 tok/s** prefill / **115.3 tok/s** sustained decode over `13,372` tokens; **59.4% VRAM**, **13.20 GiB RAM**, `RELEASE_GATE: PASS`).

## Quickstart

```bash
# Build specialized Blackwell sm_120a + AVX-VNNI engine
make -C engines/blackwell_q4km

# Run C++ contract tests and Python test suite (17 tests)
g++ -std=c++17 -O2 -Wall -Wextra tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts
/opt/miniforge/envs/torch/bin/python3 -m unittest discover -s tests -v

# Launch OpenAI-compatible HTTP/SSE server (<=70% VRAM, <=15 GiB RAM, 12 cores)
bash scripts/launch.sh

# Run Protocol v2.1 benchmark + fail-closed 0-DIFF parity & release gate
/opt/miniforge/envs/torch/bin/python3 scripts/bench_protocol_v2.py \
  --backend blackwell --mode dflash2 --vram-cap-mb 10850 --ram-cap-mb 15360 \
  --cpu-threads 12 --trials 3 --out benchmarks/run.json
```

## Documentation

- [**Research Report**](docs/report.md) — Architecture, bottleneck shifts across Waves 66–109, DDD contracts, kernel mechanics, and negative results.
- [**Evidence Ledger**](docs/evidence.md) — Receipt-backed metrics, parity logs, paired ablations, and measurement boundaries.
- [**Benchmark Protocol**](docs/benchmark-protocol.md) — Frozen caps, polling methodology, and fail-closed release gates.
- [**Reproduce**](docs/reproduce.md) — Model pins, build flags, unit tests, server launch, and matched `llama.cpp` comparison.
- [**Roadmap**](docs/roadmap.md) — Memory placement map, completed waves, rejected hypotheses, and open directions.
