# Roadmap: Qwen4-35B-A3B-Cyber-GGUF Q4_K_M on RTX 5070 Ti (Blackwell SM 12.0a)

## Frozen Architectural Contract (Wave 55+)

- **Exclusive Target Model**: [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) — `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`
  - **Pinned Revision**: `2632aa1e9d49e6f005868d53ce26115cf102750d`
  - **Size**: `32,891,809,632` bytes (`30.623 GiB`)
  - **SHA-256**: `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`
  - **No lower-quant fallback**: IQ1/IQ2/IQ3/Sub10G/L4-Fast paths are retired.
- **Frozen Context & Generation Ceiling**:
  - **Context**: `131,072` tokens (frozen)
  - **Max Generation**: `16,384` tokens (frozen)
  - **256K Optimization**: Retired. Historical 256K findings (Waves 7, 18, 23, 46, 48) are preserved in `benchmarks/` and `docs/report.md`.
- **VRAM Budget Policy**:
  - Keep GPU VRAM under **10–12 GiB (< 70–80% of 16,303 MiB)** by default via `BW_VRAM_CAP_MB=11800` (`11,219 MiB` / `68.8%`) or `10240` (`9,684 MiB` / `59.4%`), offloading only cold MoE experts to local DDR5 AVX-VNNI while preserving full Blackwell INT8-TC dense layers, INT4 KV, and DFlash2.
- **Engine Pivot (Retiring `llama.cpp` Development)**:
  - `llama.cpp` is retired as a development target and retained solely as a frozen comparison baseline (`engines/baselines/llama-server-sm120/`).
  - Active engine: **`engines/blackwell_q4km/`** — stripped single-model C++17/CUDA `sm_120a` + AVX-VNNI fork compiled exclusively for the 5 dtypes in `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`Q4_K`, `Q8_0`, `IQ4_NL`, `BF16`, `F32`) + `Q4_0` (DFlash2 drafter).

## Tensor Footprint & RTX 5070 Ti (16,303 MiB) Memory Architecture

| Tensor Group | Dtype | Size (GiB) | Placement |
|---|---|---:|---|
| Routed MoE Experts (40L × 256E × 1.6875 MiB) | `Q4_K` | 16.875 | Hot experts in GDDR7 VRAM (capped via `BW_VRAM_CAP_MB`: ~36% @ 10 GiB, ~45% @ 11.5 GiB, 61.7% uncapped); cold misses execute on 16T i7-14700F AVX-VNNI in local DDR5 + 220 MiB async H2D prefill staging |
| Dense Attention / GDN / Shared Experts / `lm_head` | `Q8_0`, `BF16`, `F32`, `Q4_K` | 2.495 | 100% GPU VRAM (`s8tc_packed` 16×32 INT8-TC layout for Q8_0/Q4_K) |
| PLE N-gram Table (`per_layer_token_embd.weight`) | `IQ4_NL` | 10.729 | Host UVA RAM with `POSIX_FADV_DONTNEED` page-cache dedup (0 MiB VRAM, 0 post-load disk I/O) |
| Token Embeddings (`token_embd.weight`) | `Q8_0 → BF16` | 0.950 | Host UVA RAM (0 MiB VRAM) |
| KV Cache (`131,072` tokens, 10 QSA layers) | `INT4` | 0.68 | GPU VRAM |
| DFlash2 Lossless Speculative Drafter | `Q4_0` | 0.40 | GPU VRAM (0-diff greedy target verification, `T=4`) |

## Blackwell `sm_120a` Specialization Milestones

1. **Wave 55–58 (Engine Strip, Blackwell INT8-TC Q4_K Prefill & Async H2D Staging)** — *Complete*:
   - Stripped Metal, Ampere (`sm_86`), `engine.cu`, and 10 unused quant formats (651 → 292 kernels, 20 MB → 6.5 MB binary, 0 register spills on all Q4_K paths).
   - Added Blackwell `sm_120a` INT8 Tensor Core (`mma.sync.aligned.m16n8k32.s32.s8.s8.s32`) fused MoE prefill for `GGML_TYPE_Q4_K` with exact `-dmin * m * x_s` handling and 128-bit `uint4` `__ldg` loads.
   - Async H2D contiguous-slab cold-expert staging (`BW_ASYNC_PF_STAGE=1`): **+80.8% prefill** (`803.5 → 1,452.4 tok/s` on `occ_16k`, 0-diff).
   - EcoSpec `BW_VERIFY_T=4` peak + full `112K→16K` (`130,987` tok) verified **7/7 needle PASS** (`57.5 tok/s`).
2. **Wave 59–60 (Hybrid GDDR7 + Fused 16T AVX-VNNI Cold-Expert MoE)** — *Complete*:
   - Hot experts run on 896 GB/s GDDR7; ONLY cold misses execute concurrently on 16-thread i7-14700F AVX-VNNI (`vpdpbusd`, single fused OpenMP region/layer, 180× less PCIe traffic, 512/512 exact 0-diff parity).
   - Full Wave 60 matrix (`benchmarks/wave60_blackwell_q4km_128k.json`, `15,614 MiB` VRAM, `19.7–20.0 GiB` RSS): `rust_1k` **`86.5 tok/s`** (+48.4% vs `llama-server-sm120`), `code_edit_1k` **`87.2 tok/s`** (+42.5%), `cyber_audit_1k` **`71.9 tok/s`**, `occ_8k..124k` **`1,524–1,549 tok/s` prefill** / `53.8–61.6 tok/s` decode, **`occ_112k_gen_16k` `90.0 tok/s` decode (`1,546.4 tok/s` prefill, 272.6s wall, 7/7 needle PASS)**.
3. **Wave 61 (VRAM-Capped <70% Envelope & Benchmark Protocol v2)** — *Verified*:
   - Implemented `BW_VRAM_CAP_MB` (caps expert VRAM residency while keeping full Blackwell INT8-TC dense + AVX-VNNI cold MoE) and fixed `rebalance_experts()` to atomically sync `d_exp_ptrs_gpu_only` + `h_cold_host_ptrs` during multi-turn serving.
   - Verified Protocol v2 harness (`scripts/bench_protocol_v2.py`) at **`11,219 MiB` (`68.8%` VRAM)**: `55.9` (`RUST_1K`), **`65.4`** (`CODE_EDIT_1K`, beating `llama-server-sm120` using 4.4 GiB less VRAM), **`69.9`** (`TOOL_CALLING`, JSON 3/3 PASS, `0 B` storage delta); and at **`9,684 MiB` (`59.4%` VRAM)**: `45.5` / `56.5` / `61.9 tok/s` (JSON 3/3 PASS, `0 B` storage delta).
