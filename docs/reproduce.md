# Reproduction Guide

## 1. Environment & Pinned Model

- **Hardware**: NVIDIA RTX 5070 Ti (`16,303 MiB`, `sm_120a`), Intel Core i7-14700F (`8P + 12E`, capped at `12` cores), DDR5 host RAM, NVMe SSD, Windows/WSL2 Linux.
- **Model**: [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, `32,891,809,632` B) + repacked `cyber_q4km.q4iq` + `models/DFlash2/dflash2_q4.q4iq`.

## 2. Build & Unit Tests

```bash
# Build specialized Blackwell sm_120a + AVX-VNNI binary
make -C engines/blackwell_q4km

# Run C++ contract unit tests (MemoryBudgetContract, SpeculativeStateGuard, ConfidenceVerifyPolicy, ColdSchedulePolicy)
g++ -std=c++17 -O2 -Wall -Wextra tests/test_contracts.cpp -o /tmp/test_contracts \
  && /tmp/test_contracts && rm -f /tmp/test_contracts

# Run Python test suite (release gate, serving worker lifecycle/deadlines, DFlash2 Q4_0 codec)
/opt/miniforge/envs/torch/bin/python3 -m unittest discover -s tests -v
```

## 3. Run Benchmarks

```bash
# Full Wave 109 certified suite (n=3 + 0-DIFF parity + 5/5 tool gate + fail-closed release gate)
BW_VRAM_CAP_MB=10850 BW_RAM_CAP_MB=15360 BW_CPU_THREADS=12 \
BW_CONF_SPEC=1 BW_COLD_SCHED_LPT=1 BW_DECODE_PLE_OVERLAP=1 \
/opt/miniforge/envs/torch/bin/python3 -u scripts/bench_protocol_v2.py \
  --backend blackwell --mode dflash2 --trials 3 \
  --out benchmarks/wave109_repro_n3.json

# Full 8K–124K + 112K->16K occupied-context sweep (6/6 needle recall)
BW_VRAM_CAP_MB=10850 BW_RAM_CAP_MB=15360 BW_CPU_THREADS=12 \
BW_CONF_SPEC=1 BW_COLD_SCHED_LPT=1 BW_DECODE_PLE_OVERLAP=1 \
/opt/miniforge/envs/torch/bin/python3 -u scripts/bench_protocol_v2.py \
  --select none --occupied-sweep \
  --out benchmarks/wave109_occupied_repro.json

# Optional A/B toggles (disable Wave 109 LPT scheduler / L0 PLE overlap or Wave 108 confidence gating)
BW_COLD_SCHED_LPT=0 BW_DECODE_PLE_OVERLAP=0 /opt/miniforge/envs/torch/bin/python3 -u scripts/bench_protocol_v2.py \
  --trials 3 --skip-parity --select RUST_1K,CODE_1K,CODE_EDIT_1K,VERBATIM_EDIT \
  --out /tmp/ab_w108.json
```

## 4. Launch OpenAI-Compatible Server

```bash
bash scripts/launch.sh
```

Serves `/v1/chat/completions` (streaming SSE & non-streaming) on port `8000` with explicit worker deadlines, bounded queues, and `BW_VRAM_CAP_MB=10850`, `BW_RAM_CAP_MB=15360`, `BW_CPU_THREADS=12`.

## 5. Matched `llama.cpp` Baseline

```bash
/opt/miniforge/envs/torch/bin/python3 scripts/bench_protocol_v2.py \
  --backend llama --cpu-threads 12 --llama-ctx 131072 \
  --trials 3 --out benchmarks/llama_repro.json
```
