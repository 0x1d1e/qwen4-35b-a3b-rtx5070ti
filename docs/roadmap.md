# Roadmap

## Memory Placement Architecture (`16,303 MiB` VRAM / `15,360 MiB` Host RAM)

| Tensor Group | Dtype | Size | Placement |
| :--- | :--- | :---: | :--- |
| Dense Attn / GDN / Shared Experts / `lm_head` | `Q8_0`, `BF16`, `F32`, `Q4_K` | 2.50 GiB | 100% GDDR7 (`s8tc_packed` INT8-TC) |
| INT4 KV Cache (`131,072` ctx, 10 QSA layers) | `INT4` | 0.68 GiB | 100% GDDR7 |
| DFlash2 Speculative Drafter | `Q4_0` | 0.40 GiB | 100% GDDR7 (`graph_df_draft`, per-step confidence `vt ∈ {4, 6, 8}`, 0-DIFF) |
| Routed MoE Experts (40L × 256E) | `Q4_K` | 16.88 GiB | Hot (~41% + idle prefill slab) in GDDR7; cold in DDR5 via 12T LPT-pipelined AVX-VNNI |
| PLE N-gram Table (`per_layer_token_embd`) | `IQ4_NL` | 10.73 GiB | NVMe `O_DIRECT` + 20 MiB lock-free RAM cache + Layer-0 GPU overlap |
| Token Embeddings (`token_embd`) | `BF16` | 0.95 GiB | NVMe `O_DIRECT` + 16 MiB lock-free RAM cache |

## Completed Milestones

- **Waves 55–66**: Stripped single-model `sm_120a` engine, INT8-TC `Q4_K` prefill, triple-cap enforcement (`<=70%` VRAM, `<=15 GiB` RAM, `<=12` cores), `O_DIRECT` PLE/embed streaming, 0-DIFF speculative parity.
- **Waves 87–98**: `BW_VRAM_CAP_MB=10850` promotion, hot P-core spin pool, AVX2 Q8 activation quantization, zero-copy `cudaHostAllocMapped` D2H/H2D, fused deterministic cold reduction.
- **Waves 99–101 (`89dfd99`)**: 100% per-layer CUDA graphs for `B ∈ {1, 4, 6, 8}`, `8P+4E` physical core pinning, single-dispatch dynamic tile work-stealing, 4-row zero-spill AVX-VNNI `M==1` Down microkernel.
- **Wave 102 (`d05c466`)**: DDD + Pragmatic Refactor — fail-closed `RELEASE_GATE`, canonical eager/graph layer helpers (`run_layer_pre_canonical` / `run_layer_moe_canonical`), `engine_contracts.hpp` (`MemoryBudgetContract`, `SpeculativeStateGuard`), sysfs topology discovery with affinity verification, bounded serving worker lifecycle with request deadlines.
- **Waves 103–105 (`7d2bac5`–`3a8e29a`)**: Persistent grow-only `ColdMoeWorkerPool`, canonical 4-row `MT ∈ {1,2}` AVX-VNNI microkernel, lock-free zero-barrier Phase 1→2 work-stealing, async Layer-0 PLE prefetch, and certified 131K occupied sweep (`6/6` needle, `102.9 tok/s`).
- **Waves 106–107 (`f68e1de`–`a9a4e80`)**: Canonical `compute_output_hc_hidden()` + `TRC2` teacher-state dumper (`94.97%` argmax match), 110K-token coding trace collector, `Q4IQCodec` + bit-exact GPU `q4_0_ste` + `topk_soft_kl_loss` distillation trainer. Stock `dflash2_q4.q4iq` empirically retained (`4.635` vs `4.612 E[acc]` on held-out coding traces).
- **Wave 108 (`b296539` / `8417300`)**: Canonical `ConfidenceVerifyPolicy` (`engine_contracts.hpp`) reading exact post-selector top-16 softmax probabilities from `k_df_selector_greedy_iq` via zero-copy `PinnedStepIO::df_probs[8]`. Paired coding gains `+3.9%` to `+14.3%` and `112K→131K` occupied decode at `116.7 tok/s`.
- **Wave 109 (`c5de07c`)**: Canonical `ColdSchedulePolicy` (`BW_COLD_SCHED_LPT=1`) applying LPT descending-`M` ordering + zero-barrier pipelined 16-tile GU→DN work-stealing across all multi-thread layers (`n_groups <= 128`), plus Layer-0 decode PLE overlap (`BW_DECODE_PLE_OVERLAP=1`). Certified `n=3` suite (`VERBATIM_EDIT 224.8 med / 252.3 pk`, `TOOL_CALLING 112.6`, `CYBER_AUDIT_1K 121.7`, `REASONING_4K 135.7`, `RUST_1K 132.7`) and 131K occupied sweep (`6/6` needle PASS, `8K–124K` `87.9–109.0` dec, `112K→128K` `115.3` dec, `59.4%` VRAM, `13.20 GiB` RAM).

- **Wave 113**: Double-buffered cross-chunk async `embed + PLE` prefill pipelining (`BW_PREFILL_PLE_PIPE=1` default in `prefill()` & `prefill_slot()`) + parallel QD=12 `B<=512` embed fetch (`+0 MiB` VRAM, `+10 MiB` pinned host RAM). Eliminated cold NVMe prefill stalls on non-repeating code (`8K_cold 782.8 → 866.7 tok/s +10.7%`, `32K_cold 838.8 → 878.4 tok/s +4.7%`, hitting the `~883 tok/s` PCIe H2D roofline); certified 131K occupied sweep (`benchmarks/wave113_occupied_sweep_128k.json`: `RELEASE_GATE: PASS`, `0-DIFF` `256/256` RUST + `411/411` TOOL, `6/6` needle PASS, flat `9,684 MiB / 59.4%` VRAM).
- **Wave 114**: Lazy-cached per-layer CUDA graphs for multi-slot continuous batching (`BW_BATCH_GRAPHS=1` default, `ensure_batch_layer_graphs(B)` -> `g_mb_pre[40]` + `g_mb_moe[40]`, `+12 MiB` VRAM). Paired A/B (`benchmarks/wave114_batch_graphs.json`, strict `10850` VRAM / `15 GiB` RAM / `12` cores / `0-DIFF` `32/32` parity): `B=2 79.5 → 94.8 tok/s (+19.2%, 47.4/u)`, `B=4 118.9 → 132.6 (+11.5%, 33.1/u)`, `B=8 159.7 → 175.5 (+9.9%, 21.9/u, 45.58 ms/step)` (`+48.1%` vs Wave 62 `118.5` @ `10.2 GiB`/24T) at flat `9,734 MiB (59.7%)` VRAM, `12.33–12.83 GiB` RAM, `23.1%–31.2%` mean GPU.

## Empirically Rejected Hypotheses (Fail-Closed Under DoD)

- **`BW_GPU_COLD_PCT=20`**: Broke 0-DIFF greedy parity (`RUST_1K` idx 7, `TOOL_CALLING` idx 25) and regressed `RUST_1K` (`96.9` vs `100.6` TPS).
- **110K-token Soft-KL DFlash2 distillation**: Lowered calibration loss (`2.521 → 2.114` nats) but did not beat stock `dflash2_q4.q4iq` on held-out greedy `E[acc]` (`4.612` vs `4.635`).
- **4-width verify grid `{2, 4, 6, 8}` (`B=2` CUDA graph)**: 0-DIFF PASS, but fixed per-step GPU/attention/PLE latency made `B=2` sub-optimal (`RUST_1K 130.1 → 115.1`, `CODE_1K 142.7 → 134.3`).
- **Cross-request persistent `ConfidenceVerifyPolicy`**: 0-DIFF PASS, but carrying `gamma` and `lat_ms` across unrelated prompts poisoned subsequent prompts (`RUST_1K 130.1 → 120.2`, `CODE_1K 142.7 → 124.5`).
- **`_MM_HINT_NTA` + inner-loop block-ahead prefetch in `cpu_cold_moe.hpp`**: Regressed `RUST_1K` (`130.1 → 127.7`) and broke 0-DIFF parity (`idx 137 / 184`).
- **`QWEN4_PF_CHUNK > 512` (768/1024)**: `h_ple_emb_tmp` is sized for 512 tokens and larger chunks steal `~125` hot VRAM experts (`3078 → 2953`) from decode under `BW_VRAM_CAP_MB=10850`.
- **`BW_MAPPED_SYNC=1` (`k_signal_stage_seq` + host `_mm_pause()` spin)**: 0-DIFF PASS, but regressed fixed-`B=8` `RUST_1K` (`112.1 → 109.1 tok/s`, `-2.7%`) due to per-layer `__threadfence_system()` + WDDM `cudaStreamQuery` spin overhead.
- **`BW_UVA_HUGEPAGE=1` (`mmap` + `MADV_HUGEPAGE` + `cudaHostRegisterMapped`)**: 0-DIFF PASS, but regressed fixed-`B=8` `RUST_1K` (`112.1 → 111.0 tok/s`, `-1.0%`) vs native `cudaHostAllocMapped`.
- **`M==3` 4-row AVX-VNNI microkernel (`cpu_dot_q4k_4rows_fixed<3>`)**: Regressed `RUST_1K` (`124.1 → 112.9 tok/s`, `B=8` `30.28 → 33.79 ms/step`) due to AVX2 YMM register spilling in the 12-accumulator inner Q4_K loop.

- **Wave 112 2M-token `TRC2` DFlash2 distillation (`b61e83f`)**: Collected `2,000,720` tokens (`3,795` traces, `10` shards, `96.98%` teacher `final_h` argmax parity) and ran 3 ablations (`kl_alpha=0.7` QAT `lr=1.2e-4` 4k steps, `--bf16-only` `kl_alpha=0.05` `lr=3e-5` 1.5k steps, QAT `kl_alpha=0.05` `lr=2e-5` 1.5k steps). All 3 lowered `val_loss` (`3.123 → 2.810–2.916`) but strictly degraded held-out `E[acc]` (`3.899 → 3.756–3.790` on-policy, `3.946 → 3.791–3.855` all-val). Stock `dflash2_q4.q4iq` retained; `46 GiB` shards pruned.
- **Wave 111 1-level Top-2 tree speculation on 30L GDN + 10L QSA**: Killed on first-principles math (`~+0.07–0.10 E[acc]` vs high custom recurrence/commit complexity).

## Open Directions

- All planned roadmap milestones through Wave 114 are completed and receipt-backed under the frozen triple-cap `0-DIFF` contract.

### Wave 115 (SHIPPED) — Dynamic Paged KV Allocator + Multi-B LRU CUDA Graph Cache
- **Change**: Replaced static `slot_max_seq = 131K / max_slots` KV partitioning with a shared `256`-token paged KV block pool (`512` pages = `131,072` tok, `d_kv_page_table` 32 KiB VRAM, `BW_PAGED_KV=1` default ON) across `k_qsa_qkv_rope_store_kv_iq`, `k_qsa_splitkv_gqa8_iq`, and `k_qsa_gqa8_f16tc_iq` (paged Tensor Core prefill), KV-page-aware admission & graceful pool-full finish in `--serve-batch`, plus LRU-bounded multi-`B` CUDA graph caching (`BW_BATCH_GRAPH_CACHE_MAX=8`).
- **Receipt (`benchmarks/wave115_paged_kv_dynamic.json`, `ALL_PASS=True`, `BW_CPU_THREADS=12`, `BW_VRAM_CAP_MB=10850`, `BW_RAM_CAP_MB=15360`, `BW_GPU_COLD_PCT=0`)**:
  - Paired A/B (`BW_PAGED_KV=0 -> 1`, both graphed): `B=2` `96.7 -> 96.8 tok/s` (`+0.1%`, `48.4/u`, `32/32 0-DIFF`), `B=4` `145.7 -> 177.1 tok/s` (`+21.5%`, `44.3/u`, `32/32 0-DIFF`), `B=8` `199.6 -> 225.3 tok/s` (`+12.9%`, `28.2/u`, `35.50 ms/step`, `32/32 0-DIFF`), flat `9,734 MiB (59.71%)` VRAM (`+0 MiB`), `12.96–13.33 GiB` RAM, `14.6%–15.7%` mean decode GPU.
  - Live `--serve-batch --max-slots 8` (`READY 8 131072`): solo `24K` prompt PASS (`383.7 pf / 45.3 dec tok/s`), asymmetric concurrent burst (`18K+4K+1K+512`) + mid-flight page reuse (`reuse_a 2K`, `reuse_b 1K`) PASS with **`24/24 0-DIFF`** fragmented-page vs solo parity at `9,764 MiB (59.89%)` peak VRAM (`+30 MiB` for 4 cached `B` graph sets) and `13.39 GiB` RAM.

### Wave 116 (AUDITED / SUBSUMED) — In-Graph Verify Truncation via MoE Routing Masking
- **Audit**: Strictly subsumed by existing `{4, 6, 8}` `ConfidenceVerifyPolicy` + per-width layer graphs (`g_l_pre` / `g_l_moe`), which skip GDN, QSA, shared expert, and LM head work in addition to cold MoE; `T=2` was already rejected in prior 4-width `{2,4,6,8}` ablation.

### Wave 117 (SHIPPED) — Multi-Slot Staged Async Prefill + Idle-Slab Decode MRU Cache
- **Change**: Removed obsolete `if (max_slots > 1) use_async_pf_stage = false;` guard in `engines/blackwell_q4km/csrc/engine_iq.cu`, unlocking `d_exp_stage` prefill H2D streaming + decode MRU expert caching for `--serve-batch`.
- **Receipt (`benchmarks/wave117_multislot_stage_prefill.json`, `ALL_PASS=True`, `BW_CPU_THREADS=12`, `BW_VRAM_CAP_MB=10850`, `BW_RAM_CAP_MB=15360`, `BW_GPU_COLD_PCT=0`)**:
  - Multi-slot prefill (`max_slots=8`, `READY 8 131072`): `solo_24k` **`383.7 -> 839.3 tok/s` (+118.7% / 2.19x)**, `mix_18k` **`389.3 -> 853.3 tok/s` (+119.2%)**, `mix_4k` **`828.8 tok/s`**, `reuse_a 2K` **`812.7 tok/s`**, `reuse_b 1K` **`813.5 tok/s`**, `24/24 0-DIFF` fragmented parity.
  - Multi-slot paged decode: `B=2` **`102.4 tok/s`** (`51.2/u`, `19.53ms`), `B=4` **`175.7 tok/s`** (`43.9/u`, `22.76ms`), `B=8` **`228.1 tok/s`** (`28.5/u`, `35.07ms`), all **`32/32 0-DIFF`**, peak VRAM **`9,666–9,706 MiB (59.3%–59.5%)`**, RAM **`13.33–13.77 GiB`**, decode GPU **`15.8%–16.1%`**.

### Wave 118 (AUDITED / NO-OP KEEP) — Register-Resident 128x128 GDN Decode vs Fused Gated Norm
- **Audit**: `k_gdn_recurrence_iq` already holds `float S[8]` per thread in FP32 registers across the `B`-token loop at `512` CTAs (`7.3` CTAs/SM on 70-SM RTX 5070 Ti); fusing `k_gdn_norm_gate_q8` would collapse grid size to `32` CTAs (`0.45` CTAs/SM). Kept as-is.

### Optimization Track Knowledge Base (`techniques/` + `scripts/techniques_db.py`)
- Added Markdown-first corpus of kept wins, audited designs, and fail-closed rejections across Waves 1–118 with pure-stdlib SQLite FTS5 BM25 search (`python3 scripts/techniques_db.py build && python3 scripts/techniques_db.py search "<query>" --json`).
