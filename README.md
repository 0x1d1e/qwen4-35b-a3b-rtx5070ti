# Qwen4-35B-A3B-Cyber (`Q4_K_M`) on RTX 5070 Ti

A single-model Blackwell (`sm_120a`) + Intel AVX-VNNI hybrid inference engine for [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`, 30.62 GiB) running inside **<= 70% VRAM**, **<= 15 GiB host RAM**, and **<= 12 CPU cores** on a Windows/WSL2 workstation (RTX 5070 Ti 16 GB + Core i7-14700F).

At Wave 101 (`89dfd99`), it reaches **215.3 tok/s peak** (`197.4` median) on verbatim code edits, **117.1–145.3 tok/s** on 1K coding/editing, **102.7 tok/s** on tool calling (`5/5` schema + execution gate), and **96.3 tok/s** sustained over 6.6K tokens—at **0-DIFF greedy parity** against non-speculative decode.

## Hard Contract

| Constraint | Value | Enforcement |
| :--- | :--- | :--- |
| Model | `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`32,891,809,632` B) | Single quant; no lower-bit fallback |
| Context / Max Gen | `131,072` / `16,384` tokens | Frozen across all runs |
| Peak VRAM | `<= 70%` (`<= 11,412 MiB` of `16,303 MiB` global) | 50 ms `nvidia-smi` polling; `BW_VRAM_CAP_MB=10850` |
| Mean GPU Util | `<= 70%` | 50 ms continuous polling |
| Host RAM | `<= 15 GiB` (`<= 15,360 MiB`) | Process tree + page-cache delta; `BW_RAM_CAP_MB=15360` |
| CPU Cores | `<= 12` (`8P + 4E` physical cores) | `BW_CPU_THREADS=12` |
| Fidelity | 0-DIFF greedy parity (`nospec` vs `dflash2`) | `BW_GPU_COLD_PCT=0` + `5/5` tool-calling gate |

## Results (Wave 101 vs Matched 12-Thread `llama.cpp`)

All runs use identical prompts, `temperature=0, top_k=1`, 12 CPU threads, and 50 ms global `nvidia-smi` polling. Receipts: [`wave101_all_b_graphs_4row_n3.json`](benchmarks/wave101_all_b_graphs_4row_n3.json), [`wave63_llama_matched.json`](benchmarks/wave63_llama_matched.json).

| Workload | `llama-server-sm120` (12T, 75.8% VRAM) | `blackwell_q4km` Wave 101 (12T, 69.7% VRAM) | Speedup | Peak / Step Rate |
| :--- | :---: | :---: | :---: | :---: |
| `VERBATIM_EDIT` (893 tok, n=3) | 42.6 tok/s | **197.4 tok/s** | **4.63×** | 215.3 tok/s (`28.4 step/s`, `acc 7.58`) |
| `CODE_EDIT_1K` (1,024 tok, n=3) | 42.2 tok/s | **145.3 tok/s** | **3.44×** | 157.3 tok/s (`30.7 step/s`, `acc 4.74`) |
| `CODE_1K` (1,024 tok, n=3) | 42.1 tok/s | **117.1 tok/s** | **2.78×** | 128.6 tok/s (`38.4 step/s`, `acc 3.35`) |
| `TOOL_CALLING` (5/5 gate) | 42.7 tok/s | **102.7 tok/s** | **2.41×** | `5/5 PASS`, `409/409` 0-DIFF |
| `SUSTAINED_16K` (6,621 tok) | — | **96.3 tok/s** | — | `31.8 step/s`, `acc 3.03`, `478.8 MB` SSD |
| `RUST_1K` (1,024 tok, n=3) | 41.6 tok/s | **94.5 tok/s** | **2.27×** | 110.5 tok/s (`35.9 step/s`, `256/256` 0-DIFF) |

- **Caps (Wave 101)**: Peak VRAM **11,367 MiB (69.7%)**, Peak RAM **13.26 GiB (13,575.7 MiB)**, Mean GPU **49.0%–53.6%**.
- **131K Occupied Context Sweep** ([`wave91_occupied_sweep_vram10850.json`](benchmarks/wave91_occupied_sweep_vram10850.json)): **6/6 needle PASS** (`8K`–`124K` at **882.3–887.5 tok/s** prefill / **44.8–49.7 tok/s** decode; `112K→16K` at **887.8 tok/s** prefill / **60.3 tok/s** decode; **69.5% VRAM**, **13.67 GiB RAM**).

## Quickstart

```bash
# Build specialized Blackwell sm_120a + AVX-VNNI engine
make -C engines/blackwell_q4km

# Launch OpenAI-compatible HTTP/SSE server (<=70% VRAM, <=15 GiB RAM, 12 cores)
bash scripts/launch.sh

# Run Protocol v2.1 benchmark + 0-DIFF parity gate
/opt/miniforge/envs/torch/bin/python3 scripts/bench_protocol_v2.py \
  --backend blackwell --mode dflash2 --vram-cap-mb 10850 --ram-cap-mb 15360 \
  --cpu-threads 12 --trials 3 --out benchmarks/run.json
```

## Documentation

- [**Research Report**](docs/report.md) — Architecture, bottleneck shifts across Waves 66–101, kernel mechanics, and negative results.
- [**Evidence Ledger**](docs/evidence.md) — Receipt-backed metrics, parity logs, and measurement boundaries.
- [**Benchmark Protocol**](docs/benchmark-protocol.md) — Frozen caps, polling methodology, and workload gates.
- [**Reproduce**](docs/reproduce.md) — Model pins, build flags, server launch, and matched `llama.cpp` comparison.
- [**Roadmap**](docs/roadmap.md) — Memory placement map, completed waves, and open hypotheses.
