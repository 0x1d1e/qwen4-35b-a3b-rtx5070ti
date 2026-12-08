# Qwen4-35B-A3B on RTX 5070 Ti 16GB (Blackwell, SM 12.0)

Independent inference research and optimization repository dedicated exclusively to running **Qwen4-35B-A3B** (35B MoE / 3B active, 256 routed experts × 40 layers, 30 GDN + 10 QSA, 4-stream rank-256 hyper-connections, 20.5B Engram/PLE table) at maximum sustained throughput on **this machine**:

- **GPU:** NVIDIA GeForce RTX 5070 Ti 16GB (`GB203`, Blackwell `sm_120a`, 70 SMs, 48 MiB L2, 896 GB/s GDDR7, 300W TDP)
- **CPU / RAM:** Intel Core i7-14700F (28 logical CPUs, AVX2 + AVX-VNNI, 33 MiB L3) · 48 GB RAM · WSL2 Linux 6.18 · CUDA 12.9 (`nvcc 12.9.86`) / UMD 13.4

## Provenance & Inheritance

Built upon exhaustive study of the RTX 3050 6GB research repository:
- **Reference Repository:** `https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050`
- **Referenced Commit SHA:** `ad00856d8f1d9c546050d5778c6e28c1d72aa05e` (preserved untouched)
- **Inherited Foundation:** Vendored Centurion/Lightcone `engines/llama.cpp` (dynamic KV↔MoE lending, Tiered QSA KV spill, ClassLRU + S3-FIFO + L2-A Lightcone-MoE, EcoSpec, GPU-only DFlash2, Hybrid Code-Copy, Multi-Key CUDA graphs, GDN replay fusion, HC fusion, Native MTP I/O sharing), `engines/kinetic`, and the `bench_api.py` / `quality_check.py` / `bench_suite.py` / `eval_lcb_v6.py` harness.

## Objectives

1. **Outperform** Strata, Basalt, stock `llama.cpp`, and Kinetic on identical hardware and equivalent model quality.
2. **Throughput:** Target **200–250 sustained committed tok/s**, pushing toward **300+ tok/s**.
3. **Efficiency:** Simultaneously minimize VRAM, physical RAM, pinned memory, NVMe traffic, and GPU power draw.
4. **Context & Generation:** Full **256K (`262,144`)** context capacity and **32K (`32,768`)** maximum generation.
5. **Quality:** Target **≥90% BF16 task-performance recovery** (`GSQ-RCO-IQ2_S` = 96.8% BF16, `GSQ-RCO-IQ3_XXS` = 99.6% BF16).

## Architecture Shift: 6 GB SM 8.6 → 16 GB SM 12.0

| Constraint | RTX 3050 6GB (`sm_86`) | RTX 5070 Ti 16GB (`sm_120a`) | Strategic Consequence |
| :--- | :--- | :--- | :--- |
| **Usable VRAM** | `5.8 GiB` (~25% MoE resident) | **`13.6–15.5 GiB`** (**95–100% MoE resident**) | Eliminates the 65% PCIe `sync_wait` wall; `GSQ-RCO-IQ2_S` (~11.4 GB) fits **100% in VRAM** |
| **Memory BW** | `192 GB/s` GDDR6 | **`896 GB/s` GDDR7** (`4.67×`) | Decode becomes purely GDDR7-BW + kernel-launch + dequant-ALU bound |
| **Tensor Cores** | Ampere INT8/FP16 | **Blackwell 5th-Gen NVFP4 / MXFP4 (`mma.sync.aligned.kind::mxf4nvf4.block_scale`)** | Native FP4 tensor-core execution for hot/dense/MTP/DFlash2 & hybrid `GSQ-RCO + NVFP4` |
| **L2 Cache** | `2 MiB` | **`48 MiB`** (`24×`) | Active shared experts, GDN state, and hot KV tiles stay L2-resident |

See [`docs/centurion-rtx5070ti-roadmap.md`](docs/centurion-rtx5070ti-roadmap.md) for the full execution plan and ablation roadmap.

## Benchmarks

*Status: Bootstrap initialized — SM 12.0 build and model acquisition in progress. No measured results recorded yet; projections are never reported as measured results.*
