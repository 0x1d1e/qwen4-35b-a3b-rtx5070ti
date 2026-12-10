# Qwen4-35B-A3B-Cyber (`Q4_K_M`) on RTX 5070 Ti

A single-model Blackwell (`sm_120a`) + Intel AVX-VNNI hybrid inference engine for [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`, 30.62 GiB) running inside **<= 70% VRAM**, **<= 15 GiB host RAM**, and **<= 12 CPU cores** on a Windows/WSL2 workstation (RTX 5070 Ti 16 GB + Core i7-14700F).

At Wave 108 (`b296539` / `8417300`), it reaches **236.5 tok/s peak** (`205.0` median) on verbatim code edits, **130.1–168.3 tok/s** on 1K coding/editing (`41.5–42.8 step/s`), **102.8 tok/s** on tool calling (`5/5` schema + execution gate), **125.4 tok/s** sustained over 7.4K tokens, and **116.7 tok/s** sustained over 16.4K tokens at **112K→131K occupied context**—all at **0-DIFF greedy parity** under a fail-closed release gate.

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

## Results (Wave 108 vs Matched 12-Thread `llama.cpp`)

All runs use identical prompts, `temperature=0, top_k=1`, 12 CPU threads, and 50 ms global `nvidia-smi` polling. Receipts: [`wave108_conf_adaptive_vt_n3.json`](benchmarks/wave108_conf_adaptive_vt_n3.json), [`wave63_llama_matched.json`](benchmarks/wave63_llama_matched.json).

| Workload | `llama-server-sm120` (12T, 75.8% VRAM) | `blackwell_q4km` Wave 108 (12T, 59.4% VRAM) | Speedup | Peak / Step Rate |
| :--- | :---: | :---: | :---: | :---: |
| `VERBATIM_EDIT` (893 tok, n=3) | 42.6 tok/s | **205.0 tok/s** | **4.81×** | 236.5 tok/s (`28.0 step/s`, `acc 7.33`) |
| `CODE_EDIT_1K` (1,024 tok, n=3) | 42.2 tok/s | **168.3 tok/s** | **3.99×** | 177.7 tok/s (`41.5 step/s`, `acc 4.06`) |
| `CODE_1K` (1,024 tok, n=3) | 42.1 tok/s | **142.7 tok/s** | **3.39×** | 148.8 tok/s (`41.5 step/s`, `acc 3.44`) |
| `RUST_1K` (1,024 tok, n=3) | 41.6 tok/s | **130.1 tok/s** | **3.13×** | 137.1 tok/s (`42.8 step/s`, `256/256` 0-DIFF) |
| `TOOL_CALLING` (5/5 gate) | 42.7 tok/s | **102.8 tok/s** | **2.41×** | `5/5 PASS`, `411/411` 0-DIFF |
| `SUSTAINED_16K` (7,427 tok) | — | **125.4 tok/s** | — | `38.2 step/s`, `acc 3.28`, `410.9 MB` SSD |

- **Caps (Wave 108)**: Peak VRAM **9,684 MiB (59.4%)**, Peak RAM **13.14 GiB (13,453.7 MiB)**, Mean GPU **48.2%–61.1%**, `RELEASE_GATE: PASS`.
- **131K Occupied Context Sweep** ([`wave108_occupied_sweep_128k.json`](benchmarks/wave108_occupied_sweep_128k.json)): **6/6 needle PASS** (`8K`–`124K` at **897.0–899.4 tok/s** prefill / **68.9–97.5 tok/s** decode; `112K→16K` (`114,688 → 131,056` ctx) at **899.0 tok/s** prefill / **116.7 tok/s** sustained decode over 16,368 tokens; **59.4% VRAM**, **13.25 GiB RAM**, `RELEASE_GATE: PASS`).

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

- [**Research Report**](docs/report.md) — Architecture, bottleneck shifts across Waves 66–108, DDD contracts, kernel mechanics, and negative results.
- [**Evidence Ledger**](docs/evidence.md) — Receipt-backed metrics, parity logs, and measurement boundaries.
- [**Benchmark Protocol**](docs/benchmark-protocol.md) — Frozen caps, polling methodology, and fail-closed release gates.
- [**Reproduce**](docs/reproduce.md) — Model pins, build flags, unit tests, server launch, and matched `llama.cpp` comparison.
- [**Roadmap**](docs/roadmap.md) — Memory placement map, completed waves, rejected hypotheses, and open directions.
