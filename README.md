<div align="center">

# `zako`

### Unified Native Blackwell (`sm_120a`) + AVX-VNNI Inference Engine for Qwen4-35B-A3B

**Zero PyTorch. Zero `llama.cpp`. One C++/CUDA binary for both `LookAtMyQuant-14.7GB` (262K) and `Cyber Q4_K_M` (131K) — strictly inside ≤ 70% VRAM, ≤ 70% GPU util, ≤ 15 GiB RAM, and ≤ 12 CPU cores.**

<p>
  <img src="https://img.shields.io/badge/CUDA-sm__120a_Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_120a"/>
  <img src="https://img.shields.io/badge/Runtime-Zero_PyTorch_C%2B%2B17-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="Zero PyTorch C++17"/>
  <img src="https://img.shields.io/badge/VRAM_Cap-%E2%89%A4_70%25_(11.14_GiB)-1F6F78?style=flat-square" alt="VRAM Cap 70%"/>
  <img src="https://img.shields.io/badge/Parity-0--DIFF_Greedy-C84B31?style=flat-square" alt="0-DIFF Parity"/>
  <img src="https://img.shields.io/badge/Context-131K_%7C_262K_NIAH_PASS-C58B2A?style=flat-square" alt="262K NIAH PASS"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4A5568?style=flat-square" alt="License"/></a>
</p>

<p>
  <a href="docs/report.md"><strong>Read the Research Essay (Distill / Goodfire Style)</strong></a> ·
  <a href="docs/architecture.md">Architecture (DDD)</a> ·
  <a href="docs/evidence.md">Evidence Ledger</a> ·
  <a href="docs/reproduce.md">Reproduce</a> ·
  <a href="techniques/README.md">Techniques KB</a>
</p>

</div>

<p align="center">
  <img src="assets/hero-journey.svg" alt="zako 135-commit performance frontier across Cyber Q4_K_M and LookAtMyQuant-14.7GB" width="100%"/>
</p>

---

## Performance at a Glance

Measured on a single **NVIDIA RTX 5070 Ti** (`16,303 MiB`, `SM 12.0`, `70 SMs`) + **Intel Core i7-14700F** (`≤ 12` cores) under Windows/WSL2 with live `nvidia-smi` polling. Every number maps to an immutable JSON receipt in [`benchmarks/`](benchmarks/).

| Model Track | Context / Gen | Decode | Prefill | NVML VRAM (`≤70%`) | GPU Util (`≤70%`) | Host RSS (`≤15G`) | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`LookAtMyQuant-14.7GB`](docs/evidence.md)** (`zako-lamq`) | **262,144** / 32,768 | **87.77 tok/s** pure (**91.02** peak) · 82.06 e2e | **352.4 tok/s** (2K) · **905.7** (256K NIAH) | **67.23%** (`10,960 MiB`) | **51.39%** | **4.34 GiB** | **ALL_PASS** |
| **[`Cyber Q4_K_M`](docs/evidence.md)** (`zako-cyber`, 30.62 GiB) | **131,072** / 16,384 | **252.3** peak (`224.8` med) verbatim · **130.6** DFlash2 · **65.4** nospec | **853 tok/s** multi-slot · **115.3** dec @ `112K→128K` | **62.76–69.5%** | **20.56–65%** | **12.10 GiB** | **ALL_PASS (0-DIFF)** |
| **Multi-User Batch (`B=8`, Paged KV)** | 131K / 16K per user | **228 tok/s** aggregate | **839–853 tok/s** (`2.19×`) | **59.5%** | ≤ 70% | ≤ 15.0 GiB | **ALL_PASS (0-DIFF)** |

---

## Quickstart

`zako` requires only `g++`, `nvcc` (`sm_120a`), and `libcublas`—**zero PyTorch, zero Triton, zero external engine submodules**.

```bash
# 1. Build unified dispatcher + both native sm_120a backends (~43s)
make -C engines/zako -j3

# 2a. Run LookAtMyQuant-14.7GB (auto-detected via manifest.json, 262K architecture)
./engines/zako/zako \
  --model models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --max-tokens 256 --max-seq 4096

# 2b. Run Cyber Q4_K_M + DFlash2 (auto-detects .q4iq, sibling .gguf PLE & expert profile)
BW_VRAM_CAP_MB=11412 BW_CPU_THREADS=12 ./engines/zako/zako \
  --model models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --mode df --max-tokens 128

# 3. Serve either model over OpenAI-compatible HTTP (/v1/chat/completions)
python3 engines/zako/tools/serve_zako.py \
  --model models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB --port 8000
```

---

## Architecture

`zako` places dense weights and hot experts in GDDR7, streams cold experts across pinned host UVA / 12-thread (`8P+4E`) AVX-VNNI microkernels, and serves the `10.73 GiB` PLE N-gram table via zero-page-cache `O_DIRECT` NVMe I/O overlapped with GPU execution.

<p align="center">
  <img src="assets/memory-architecture.svg" alt="Unified zako three-tier memory and execution topology" width="100%"/>
</p>

### Repository Layout (Domain-Driven Design)

```text
engines/zako/                  # Bounded Context 1: Unified Native sm_120a Runtime
├── csrc/zako_main.cpp         #   Auto-detecting CLI dispatcher (manifest.json vs .q4iq)
├── csrc/lamq/                 #   zako-lamq: RTR3/4 + LM5/8 + dual-stream GDN/FA + BF16 TC MoE
├── csrc/cyber/                #   zako-cyber: Q4_K_M + 12T AVX-VNNI + DFlash2 + paged KV
├── tools/                     #   serve_zako.py (unified OpenAI HTTP), serve_q4km.py, pack_q4km.py
└── Makefile                   #   Single-command build (zako, zako-lamq, zako-cyber)
docs/                          # Bounded Context 2: Distill/Goodfire Research Documentation
├── report.md                  #   Full 135-commit research essay (Commit #1 → Wave 22)
├── architecture.md            #   DDD bounded contexts, memory placement, fail-closed contracts
├── evidence.md                #   Immutable receipt-backed ledger + falsified hypotheses
├── benchmark-protocol.md      #   Hard-cap enforcement & NVML/RAM telemetry protocol
├── reproduce.md               #   Step-by-step build, test, and benchmark reproduction
└── roadmap.md                 #   Post-Wave 22 open frontiers
techniques/                    # Bounded Context 3: Accepted & Rejected Mechanism Deep-Dives
benchmarks/                    # Bounded Context 4: Immutable JSON Receipts (Waves 0–118 & 0–22)
scripts/ & tests/              # Bounded Context 5: Fail-Closed Verification & SVG Generation
```

---

## The 135-Commit Journey (Commit #1 → HEAD)

| Era | Commits | Focus | Breakthroughs & Verified Ceiling |
| :---: | :---: | :--- | :--- |
| **I** | `6e4b096` → `54998c4` | `llama.cpp` SM 12.0 & Sub-10G | NVFP4/IQ2 MMQ, Basalt 40K draft-vocab, DFlash2 `attn_mix.cur` (+73 tok/s), `splits=1` host PLE → **360.9** `CODE_EDIT_1K` / **555.5** verbatim |
| **II** | `9f8fd46` → `f514c56` | `qwen4_fast` & Falsification | Missing `IQ1_S` 0-diff kernel, **424.5** `CODE_EDIT_1K`, **657.4** adaptive copy, **248K NIAH PASS** (`11.44 GiB`); falsified `q8_1_reg`, L2 arena, persistent CTA |
| **III** | `b40f370` → `bf12923` | **Cyber `Q4_K_M` (`131K`)** | Standalone Blackwell + 12T `8P+4E` AVX-VNNI hybrid, `O_DIRECT` PLE, per-layer CUDA graphs (`-920` launches), LPT pipelining, dynamic 256-tok paged KV → **252.3** peak verbatim, **115.3** @ `112K→128K`, **228** agg (`B=8`) |
| **IV** | `259b4bc` → `a39be93` | **LAMQ (`262K`) & `zako`** | Full **256K (`262,144`) NIAH PASS (`100%` @ 131K depth, 905.7 pf)** → ditched PyTorch for zero-PyTorch native `zako` → **87.77 tok/s** pure (**91.02** peak, **4.34 GiB** RSS) + unified dual-model CLI |

<p align="center">
  <img src="assets/occupied-context.svg" alt="Long-context scaling and 100% NIAH recall across Cyber 8K-128K and LAMQ 2K-256K" width="100%"/>
</p>

---

## Documentation Index

- **[Research Essay (`docs/report.md`)](docs/report.md)** — Complete Distill.pub / GoodfireAI-style narrative from Commit #1 (`6e4b096`) through Wave 22 (`a39be93`), explaining every physical bottleneck, mechanism, and falsified hypothesis.
- **[Architecture (`docs/architecture.md`)](docs/architecture.md)** — Bounded contexts, three-tier memory topology, dual-stream CUDA Graph design, and fail-closed contracts.
- **[Evidence Ledger (`docs/evidence.md`)](docs/evidence.md)** — Every claim linked to its immutable JSON receipt in `benchmarks/`, plus the rejected-hypotheses ledger.
- **[Benchmark Protocol (`docs/benchmark-protocol.md`)](docs/benchmark-protocol.md)** — Hard-cap definitions (`≤70%` VRAM, `≤70%` GPU util, `≤15 GiB` RAM, `≤12` cores, `0-DIFF`), WSL2 NVML offset, and verification commands.
- **[Reproduction Guide (`docs/reproduce.md`)](docs/reproduce.md)** — Build, test, CLI, HTTP server, and SVG figure regeneration.
- **[Techniques KB (`techniques/README.md`)](techniques/README.md)** — 10 focused deep-dives (7 accepted mechanisms, 3 fail-closed rejections).
