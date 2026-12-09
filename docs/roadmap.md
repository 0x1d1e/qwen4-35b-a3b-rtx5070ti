# Roadmap

## Memory Placement Architecture (`16,303 MiB` VRAM / `15,360 MiB` Host RAM)

| Tensor Group | Dtype | Size | Placement |
| :--- | :--- | :---: | :--- |
| Dense Attn / GDN / Shared Experts / `lm_head` | `Q8_0`, `BF16`, `F32`, `Q4_K` | 2.50 GiB | 100% GDDR7 (`s8tc_packed` INT8-TC) |
| INT4 KV Cache (`131,072` ctx, 10 QSA layers) | `INT4` | 0.68 GiB | 100% GDDR7 |
| DFlash2 Speculative Drafter | `Q4_0` | 0.40 GiB | 100% GDDR7 (`graph_df_draft`, `T ∈ {4, 6, 8}`, 0-DIFF) |
| Routed MoE Experts (40L × 256E) | `Q4_K` | 16.88 GiB | Hot (~41% + idle prefill slab) in GDDR7; cold in DDR5 via 12T `8P+4E` AVX-VNNI |
| PLE N-gram Table (`per_layer_token_embd`) | `IQ4_NL` | 10.73 GiB | NVMe `O_DIRECT` + 20 MiB lock-free RAM cache |
| Token Embeddings (`token_embd`) | `BF16` | 0.95 GiB | NVMe `O_DIRECT` + 16 MiB lock-free RAM cache |

## Completed Milestones

- **Waves 55–60**: Stripped single-model `sm_120a` engine (651 → 292 kernels), INT8-TC `Q4_K` prefill, async H2D prefill staging, hybrid GDDR7 + AVX-VNNI cold MoE.
- **Waves 61–66**: Triple-cap enforcement (`<=70%` VRAM, `<=15 GiB` RAM, `<=12` cores), `O_DIRECT` PLE/embed streaming, idle-slab decode cache, 0-DIFF speculative parity.
- **Waves 87–92**: `BW_VRAM_CAP_MB=10850` promotion + verified 131K occupied sweep (`6/6` needle PASS, `887.8` pf / `60.3` dec at `112K→16K`).
- **Waves 94–98**: Hot P-core spin pool, AVX2 Q8 activation quantization, zero-copy `cudaHostAllocMapped` D2H/H2D, AVX2 per-token deterministic cold reduction fused into combine (`4.4×` less PCIe).
- **Waves 99–101 (`89dfd99`)**: 100% per-layer CUDA Graph coverage for all `B ∈ {1, 4, 6, 8}` (`T_GRID = {4, 6, 8}`), `8P+4E` physical core pinning (`69.0 GB/s`), single-dispatch dynamic tile work-stealing, and 4-row zero-spill AVX-VNNI `M==1` Down microkernel (**215.3 tok/s peak**, **102.7** tool calling, **38.4 step/s**).

## Active Refactoring & Open Hypotheses (Wave 102+)

1. **DDD & Contract Hardening (Wave 102)**: Fail-closed benchmark release gates, unified canonical eager/graph layer execution, discovered & verified CPU topology affinity, explicit serving worker deadlines/cancellation, and explicit state/memory ownership.
2. **4-row AVX-VNNI Gate/Up `M==1` microkernel**: Mirror Wave 101's 4-row Down microkernel in Phase 1 Gate/Up to cut L1 activation reloads on single-token cold experts (`0 MiB` VRAM).
3. **Asymmetric P/E tile sizing**: Give P-cores larger tiles and E-cores smaller tiles in the dynamic work-stealer to reduce atomic contention and end-of-layer tail skew (`0 MiB` VRAM).
