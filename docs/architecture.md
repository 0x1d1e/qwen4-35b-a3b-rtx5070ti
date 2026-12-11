# Architecture & Domain-Driven Design

**`zako`** is structured around **Domain-Driven Design (DDD)** bounded contexts and **Pragmatic Programming** principles (*DRY*, *Orthogonality*, *Fail-Closed Contracts*, *Zero Broken Windows*).

![Unified zako three-tier memory and execution topology](../assets/memory-architecture.svg)

---

## 1. Bounded Contexts

| Context | Directory | Responsibility & Invariants |
| :--- | :--- | :--- |
| **Inference Runtime (`zako`)** | `engines/zako/` | Single zero-PyTorch native `sm_120a` binary suite (`zako`, `zako-lamq`, `zako-cyber`). Auto-detects model format (`manifest.json` vs `.q4iq`), maps unified CLI flags, and owns all CUDA/CPU kernels. |
| **Serving Adapter** | `engines/zako/tools/` | Thin OpenAI-compatible HTTP adapters (`serve_zako.py`, `serve_q4km.py`) + offline Q4IQ packer (`pack_q4km.py`). Zero business logic duplicated from C++ runtimes. |
| **Verification & Telemetry** | `scripts/`, `tests/` | Fail-closed benchmark harnesses (`bench_protocol_v2.py`, `bench_q4km_suite.py`), release-gate unit tests (`tests/test_release_gate.py`, `tests/test_serve_worker.py`, C++ contract tests), and programmatic SVG figure generation (`gen_zako_svgs.py`). |
| **Immutable Evidence Ledger** | `benchmarks/` | Append-only JSON receipts (`wave0`..`wave118`, `wave0`..`wave22`) + hardware/model manifests. Never edited post-capture. |
| **Knowledge Base** | `docs/`, `techniques/` | Distill/Goodfire-style research essays, mechanism deep-dives, and falsified-hypothesis records (with SQLite FTS5 indexing via `scripts/techniques_db.py`). |

---

## 2. Two Specialized Backends, One Contract

Both backends share the **exact same permanent workstation hard caps** on RTX 5070 Ti (`16,303 MiB`, `SM 12.0`, `70 SMs`) + Intel Core i7-14700F:

- **Global NVML VRAM** `≤ 70%` (`11,412 MiB` / `11.14 GiB`, including WDDM desktop overhead)
- **Mean Active GPU Utilization** `≤ 70%`
- **Host RAM** `≤ 15.0 GiB` (`15,360 MiB`, process tree + OS page-cache delta)
- **CPU Threads** `≤ 12` physical cores (`8P + 4E` via sysfs topology discovery)
- **Correctness**: `0-DIFF` greedy token parity (`temperature=0, top_k=1`)

### Backend A: `zako-cyber` (`engines/zako/csrc/cyber/`)
Optimized for **`Qwen4-35B-A3B-Cyber-Q4_K_M`** (`30.62 GiB` on disk, `131,072` ctx / `16,384` max gen):
- **VRAM (`≤ 10.97 GiB`)**: 100% dense layers (`s8tc_packed` INT8-TC, `2.50 GiB`), INT4 KV cache (`0.68 GiB`, dynamic 256-tok paged pool), DFlash2 `Q4_0` speculative drafter (`0.40 GiB`), and ~41% hot MoE experts + idle prefill staging slab.
- **CPU Offload (`≤ 12.10 GiB` RSS)**: Cold MoE experts in DDR5 executed by a persistent grow-only 12-thread (`8P+4E`) AVX-VNNI pool using **4-row zero-spill `MT=1..4` Q4_K microkernels**, zero-barrier Phase 1→2 pipelining, and LPT work-stealing over zero-copy `cudaHostAllocMapped` buffers.
- **NVMe `O_DIRECT`**: `10.73 GiB` IQ4_NL PLE + `0.95 GiB` BF16 embeddings served directly from NVMe with lock-free hot-row caches (`160 MiB` + `128 MiB`) and Layer-0 GPU overlap.
- **CUDA Graphs**: Per-layer graphs (`g_l_pre`, `g_l_moe`) across `B ∈ {1, 4, 6, 8}` and multi-B LRU graph cache for `--serve-batch`, eliminating `~920` WDDM launches/step.

### Backend B: `zako-lamq` (`engines/zako/csrc/lamq/`)
Optimized for **`Qwen4-35B-A3B-LookAtMyQuant-14.7GB`** (`262,144` ctx / `32,768` max gen):
- **VRAM (`10,960 MiB` NVML = `67.23%`)**: Dense `LM5/LM8/NVFP4R` (`3.29 GiB`) + `69.5%` of all `RTR3/RTR4` MoE sides resident in GDDR7 (`92.8%` live decode hit rate, `97.4–98.0%` at 2K–8K).
- **Pinned Host UVA (`4.34 GiB` RSS)**: Remaining `30.5%` cold MoE sides read via 100% coalesced `uint4`-staged bursts over PCIe UVA, paired with a **batched per-side zero-VRAM live hot-expert swapper** (`adapt_hot_experts`) and Host `Q8_0` KV cache supporting up to `262,144` tokens.
- **Dual-Stream Execution (`T=1` CUDA Graph)**:
  - **GDN (30 layers)**: `gdn_z + in_proj_a + in_proj_b` on `stream2` overlapped behind `gdn_qkv + conv1d` on `stream1`.
  - **Full Attention (10 layers)**: `k_proj + v_proj + idx_qk` on `stream2` overlapped behind `q_proj + q_norm_rope` on `stream1`.
  - **MoE (40 layers)**: Shared expert (`LM8`) on `stream2` overlapped behind fused Router + Top-8 Routed Experts on `stream1`.
- **Prefill (`T > 1`)**: 1-launch embedding replicator + zero-extra-VRAM **BF16 Tensor-Core `cublasGemmEx` MoE prefill** (partitioning the existing `32 MiB` `d_w_dequant` buffer into `[4 MiB weight | 8 MiB x_bf16 | 16 MiB y_f32]` for experts with `c ≥ 4`, and coalesced grouped kernels for `c < 4`).

---

## 3. Fail-Closed Invariants

1. **No Silent Fallbacks**: Missing telemetry (`0` NVML samples or `0` RAM samples), any cap exceedance, or any 1-token parity mismatch fails the release gate with a nonzero exit code (`engines/zako/csrc/cyber/engine_contracts.hpp`, `tests/test_release_gate.py`).
2. **Immutable Receipts**: Every number in `README.md`, `docs/`, and `assets/*.svg` is traceable to a checked-in JSON file under `benchmarks/`.
3. **Zero External Runtime Lock-In**: Building `zako` requires only `g++`, `nvcc` (`sm_120a`), and `libcublas`—no PyTorch, no Triton, no `llama.cpp` submodule.
