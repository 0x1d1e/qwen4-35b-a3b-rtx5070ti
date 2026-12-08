# Project Centurion-5070Ti — Roadmap to 200–300+ Sustained TPS on RTX 5070 Ti 16GB (SM 12.0)

> **Reference Provenance:** Inherited from [`LazyGreed/qwen4-35b-a3b-rtx3050`](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) @ commit `ad00856d8f1d9c546050d5778c6e28c1d72aa05e` (preserved unchanged).
> **Target Machine (Exclusive):** RTX 5070 Ti 16GB (`sm_120a`, 70 SMs, 48 MiB L2, 896 GB/s GDDR7, 300W TDP) · Intel i7-14700F (28T, AVX2/AVX-VNNI) · 48 GB RAM · WSL2 Linux 6.18 · CUDA 12.9 / UMD 13.4.

## 1. SM 12.0 Hardware & ISA Ground Truth

- **NOT Datacenter SM 10.0:** GeForce Blackwell (`sm_120a`) has **no `tcgen05` (UMMA)**, **no TMEM**, **no Hopper `wgmma`**, and **1×1×1 clusters only**.
- **Native SM 12.0 Fast Paths:**
  - `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::[2X|4X]` (native NVFP4/MXFP4 warp-level tensor core MMA)
  - `mma.sync.aligned.kind::f8f6f4.m16n8k32` (mixed FP8/FP6/FP4)
  - 48 MiB L2 cache (`L2::256B` hints) + 896 GB/s GDDR7
  - Mandatory CUDA Graph capture (`GGML_CUDA_GRAPH_MULTI_KEY=1`) to eliminate 15–20 µs eager launch overhead per GEMM across 40 layers.

## 2. Empirical Bottleneck Analysis & Phases

### Phase 0 — Head-to-Head Baselines & SM 12.0 Roofline
- Build `engines/llama.cpp` natively for `CMAKE_CUDA_ARCHITECTURES="120a-real"` (`CUDA 12.9`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_NATIVE=ON`).
- Measure competing engines on this exact machine under identical prompts, sampling, context occupancy, and sustained generation (committed tokens only):
  1. **Strata `0.1.75.1`** (local `/home/kosal/mopd/runs/strata/bin/strata`)
  2. **Centurion `llama.cpp` SM 12.0** (`GSQ-RCO-IQ2_S` 100% VRAM-resident, `IQ3_XXS`, `Q4_K_M`)
  3. **Basalt** (if buildable/available for `sm_120`) & **Kinetic** (`engines/kinetic`)
- Profile per-kernel breakdown (MMVQ vs MMQ vs NVFP4, GDN, QSA, Hyper-Connections, DFlash2/MTP draft, CUDA graph sync).

### Phase 1 — 100% VRAM Residency & Zero-Transfer Pipeline
- Fit entire `GSQ-RCO-IQ2_S` trunk (~11.4 GB) + GPU-only `DFlash2` (`Q4_0` / `NVFP4`, ~220 MiB) + 256K Tiered/Paged KV (`q4_0` / `3-bit`) inside the RTX 5070 Ti 16GB VRAM envelope with **0% MoE PCIe transfers**.
- Bounded Engram/PLE caching in host RAM / lazy `mmap` to minimize physical RAM, pinned memory, and NVMe reads simultaneously.

### Phase 2 — GSQ-RCO + NVFP4 Hybrid Format & SM 12.0 Tensor-Core Execution
- **Key Insight:** `GSQ-RCO-IQ2_S` compresses cold/routed MoE experts to `1.75–2.75 bpw` (fitting all 256×40 experts in ~11.4 GB VRAM), while hot dense projections (`attn_qkv`, `attn_out`, `shexp`, `output.weight`, `DFlash2`/`MTP`) and high-sensitivity early MoE layers benefit massively from native SM 12.0 **NVFP4 (`GGML_TYPE_NVFP4`)** tensor-core execution (`mma.sync.aligned.kind::mxf4nvf4.block_scale`) during speculative verify batches (`M = 4..16`) and prefill (`M >= 16`).
- Build an offline **GSQ-RCO + NVFP4 hybrid converter** that converts dense projections, shared experts, `DFlash2` drafter, and top-sensitivity layers to `NVFP4` while preserving `GSQ-RCO` 2–3-bit routed experts (all fitting in 16 GB VRAM).
- Optimize `mmvq` / `mmq` tile-level fused dequantization for `IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`NVFP4` specifically for `sm_120a` (70 SMs, 48 MiB L2, warp scheduling for `M = 1..16`).

### Phase 3 — Speculative Decoding Push (DFlash2 NVFP4 + EcoSpec + Hybrid Code-Copy + Adaptive Verification)
- Requantize `DFlash2` to `Q4_0` and `NVFP4` for sub-millisecond SM 12.0 drafting (`<0.6 ms/cycle`).
- Tune `EcoSpec` cost model (`T0`, `c_tok`) for 100% VRAM-resident GDDR7 latency (completely different curve from PCIe-bound RTX 3050: `T0 ~ 4–7 ms`, `c_tok ~ 0.3–0.6 ms`, enabling optimal `n_max = 7..15`!).
- Upgrade `LLAMA_HYBRID_COPY` (suffix-tree / n-gram code-copy) and adaptive tree/batch verification.

### Phase 4 — SM 12.0 Kernel Fusion (GDN, QSA, Hyper-Connections, Fused 3-bit/4-bit KV)
- Eliminate intermediate tensors and launch gaps across 30 GDN layers, 10 QSA layers, and 40× 4-stream rank-256 Hyper-Connection mixers.
- Evaluate fused 3-bit/4-bit KV attention (and `K8V4` / `Q4_0` / TurboQuant-style rotated KV) at 256K context capacity + 32K sustained generation.
- Full quality verification (`quality_check.py`, `bench_suite.py`, `eval_lcb_v6.py`, 256K NIAH) ensuring ≥90% BF16 recovery.
