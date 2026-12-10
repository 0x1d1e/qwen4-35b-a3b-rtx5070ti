# Fitting a 30.6 GiB MoE Model Inside 11.1 GiB VRAM at 236 tok/s

`Qwen4-35B-A3B-Cyber-Q4_K_M` is a 35B-parameter sparse MoE model (40 layers, 256 routed experts per layer, top-8 active) totaling **30.62 GiB** on disk. Running it on a single 16 GB RTX 5070 Ti under Windows/WSL2 while reserving 30% of VRAM and >30 GiB of host RAM for desktop apps imposes a three-way budget:

- **VRAM <= 11.14 GiB** (`11,412 MiB` global including WDDM overhead)
- **Host RAM <= 15.0 GiB** (`15,360 MiB` process tree + OS page-cache delta)
- **CPU <= 12 cores** on an Intel Core i7-14700F (`8P + 12E`)

At Wave 66—our first run satisfying all three caps at 0-DIFF greedy parity—`RUST_1K` decoded at `61.3 tok/s` and `VERBATIM_EDIT` at `116.0 tok/s`. By Wave 108 (`b296539` / `8417300`), those same workloads reach **130.1 tok/s** (`137.1` peak) and **205.0 tok/s** (`236.5` peak), `CODE_EDIT_1K` reaches **168.3 tok/s** (`177.7` peak), and `112K→131K` occupied-context decode sustains **116.7 tok/s** over `16,368` tokens—all without lowering quantization, breaking 0-DIFF parity, or exceeding any cap.

This report documents *why* each bottleneck dominated when it did, the exact mechanism that removed it, and the ideas that failed.

---

## 1. Where the 30.62 GiB Lives

A naive split puts layers on GPU and spills whole layers to CPU. That wastes GDDR7 bandwidth on rarely routed experts and forces dense attention/GDN projections over PCIe. Instead, we partition by tensor access frequency:

```text
30.62 GiB Q4_K_M Weights + KV + Drafter
├── GDDR7 VRAM (9.46–11.10 GiB peak / 59.4%–69.7% global)
│   ├── Dense Attn / GDN / Shared Experts / lm_head   2.50 GiB  (100% resident, INT8-TC packed)
│   ├── INT4 KV Cache (131,072 ctx, 10 QSA layers)    0.68 GiB  (100% resident)
│   ├── DFlash2 Speculative Drafter (Q4_0)            0.40 GiB  (100% resident)
│   ├── Hot Routed Experts + Idle Prefill Slab Cache ~6.10 GiB  (online decaying-LFU)
│   └── Per-layer CUDA Graphs + WDDM overhead        ~0.62 GiB
├── Host DDR5 RAM (13.14–13.25 GiB peak / 15.0 GiB cap)
│   └── Cold Routed Experts (~59%)                   ~9.98 GiB  (pinned AVX-VNNI zero-copy)
└── NVMe SSD (O_DIRECT, zero OS page-cache bloat)
    ├── PLE N-gram Table (per_layer_token_embd)      10.73 GiB  (20 MiB lock-free RAM cache + async L0 prefetch)
    └── Token Embeddings (token_embd)                 0.95 GiB  (16 MiB lock-free RAM cache)
```

---

## 2. Per-Step Execution Pipeline

Every speculative decode step drafts 7 tokens on GPU (`graph_df_draft`), reads exact post-selector top-16 softmax probabilities over zero-copy `PinnedStepIO::df_probs[8]`, picks the optimal graph-covered verify width `vt ∈ {4, 6, 8}` via `bw_contract::ConfidenceVerifyPolicy`, and executes 40 overlapped GPU+CPU layers:

```text
[GPU Stream: Blackwell sm_120a]                    [CPU Pool: 12T Sysfs-Pinned AVX-VNNI]
   │                                                  │
   ├─ graph_df_draft (DFlash2 Q4_0)                   │
   │   └─ k_df_selector_greedy_iq ──(df_probs[7])────▶├─ ConfidenceVerifyPolicy → vt ∈ {4,6,8}
   │                                                  │
   ├─ g_l_pre[b][l] (CUDA Graph, canonical helper)    │  (persistent grow-only spin pool)
   │   ├─ Attention / GDN + Router                    │
   │   └─ k_mirror_cold_d2h ──(zero-copy D2H)────────▶├─ Lock-free Phase 1→2 tile work-stealing
   │                                                  │   ├─ 4-row zero-spill AVX-VNNI (MT ∈ {1,2})
   ├─ g_l_moe[b][l] (CUDA Graph, canonical helper)    │   ├─ Inline AVX2 Q8 quant on last GU tile
   │   ├─ Hot Experts (GDDR7 INT8-TC)                 │   └─ Zero-barrier transition into DN tiles
   │   └─ (overlapped with CPU cold MoE)              │
   ├─ k_hc_combine_cvec_norm_q8 ◀─(zero-copy H2D)─────┴─ AVX2 deterministic per-token reduction
   │   (fuses cold sum via 64-bit slot bitmask)
```

---

## 3. Four Bottleneck Regimes (Waves 66 → 108)

Profiling every layer (`BW_PROFILE_LAYERS=1`, `BW_PROFILE_ROOFLINE=1`) exposed four distinct regimes.

| Wave | Commit | Mechanism | `RUST_1K` | `CODE_1K` | `CODE_EDIT_1K` | `VERBATIM_EDIT` | `TOOL` | `SUST_16K` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 66 | `wave66` | 0-DIFF parity + `O_DIRECT` PLE | 61.3 | 71.4 | — | 116.0 | 55.4 | — |
| 91 | `532b006` | `10850 MiB` cap + 131K sweep | 69.9 | 73.5 | 86.1 | 136.2 | 62.9 | 65.8 |
| 97 | `050293c` | Zero-copy `cudaHostAllocMapped` D2H/H2D | 73.3 | 82.8 | 93.5 | 143.7 | 74.6 | 82.0 |
| 101 | `89dfd99` | Graphs `B={1,4,6,8}` + 4-row `M==1` Down | 94.5 | 117.1 | 145.3 | 197.4 (`215.3` pk) | 102.7 | 96.3 |
| 105 | `349b962` | Canonical 4-row `MT∈{1,2}` + zero-barrier steal + async PLE | 100.6 | 122.7 | 122.2 | 190.4 (`216.9` pk) | 98.7 | 100.3 |
| **108** | **`b296539`** | **Confidence-gated per-step `vt ∈ {4,6,8}` (`df_probs[7]`)** | **130.1** | **142.7** | **168.3** | **205.0 (`236.5` pk)** | **102.8** | **125.4** |

*All numbers are median decode tok/s (`n=3` on 1K suites, `n=1` on `TOOL` and `SUST_16K`).*

### Regime A: Host-Device Synchronization & Copy Overhead (Waves 94–98)
- **Zero-copy mapped host buffers (Waves 96–97)**: Moving `h_cold_packed` and cold activation mirrors to `cudaHostAllocMapped` eliminated 80 explicit `cudaMemcpyAsync` calls per step.
- **CPU-side deterministic reduction (Wave 98)**: Reducing cold expert outputs per token on CPU before GPU combine cut H2D PCIe payload by `4.4×` while keeping exact deterministic FP32 summation order.

### Regime B: CPU Cold MoE DDR5 & Heterogeneous Load Imbalance (Waves 99–105)
- **Physical core topology (`8P + 4E`)**: Sysfs-discovered physical cores (`69.00 GB/s`) beat `8P + 4SMT` (`61.09 GB/s`) by `+12.9%`.
- **Zero-barrier work-stealing + 4-row `MT ∈ {1,2}` AVX-VNNI (Waves 100–105)**: Lock-free atomic tile stealing eliminated P-core stalls waiting on E-cores; 4-row zero-spill AVX-VNNI halved activation loads for both `M==1` and `M==2`; async Layer-0 PLE prefetch overlapped NVMe reads with prefill/decode.

### Regime C: Architecture & Verification Hardening (Wave 102)
- **DDD + Pragmatic Refactor (`d05c466`)**: Unified eager and CUDA-Graph execution around single canonical layer helpers (`run_layer_pre_canonical`, `run_layer_moe_canonical`), centralized budget/state invariants in `engine_contracts.hpp`, enforced fail-closed `RELEASE_GATE` (rejecting missing telemetry, parity diffs, or cap breaches), and added bounded deadlines to `serve_q4km.py`.

### Regime D: Wasted Speculative Verify Width on Low-Confidence Steps (Wave 108)
- **Bottleneck**: Legacy adaptive speculation relied on a lagging acceptance EMA across prior steps, forcing `B=8` verify (`943 MB` cold DDR5 read, `42.5 ms`) even when the current draft block had low confidence on token 1–2.
- **Causal mechanism**: `k_df_selector_greedy_iq` already computes exact post-bigram scores `s_sc[0..15]` for every draft position `s ∈ 0..6`. Emitting the 7 top-16 softmax probabilities (`28 B`) into zero-copy `PinnedStepIO::df_probs` costs **0 extra kernels and 0 extra VRAM**. `bw_contract::ConfidenceVerifyPolicy` evaluates `E[acc | vt] / lat_ms[vt]` with online-calibrated `q_s = p_s^gamma` and selects `vt ∈ {4, 6, 8}` *before* target verification.
- **Measured result**: Roofline confirmed sharp separation (`B=4: 27.8 ms / acc 2.09`, `B=6: 36.2 ms / acc 3.20`, `B=8: 42.5 ms / acc 5.33`), cutting cold storage I/O by `28.1%` on `RUST_1K` and boosting paired throughput by **`+11.5%` (`RUST_1K`)**, **`+3.9%` (`CODE_1K`)**, **`+14.3%` (`CODE_EDIT_1K`)**, and **`+13.4%` sustained at `112K→131K` occupied context (`116.7 tok/s`)**.

---

## 4. Negative Results (Rejected Fail-Closed)

1. **`BW_GPU_COLD_PCT=20`**: Failed 0-DIFF greedy parity (`RUST_1K` idx 7, `TOOL_CALLING` idx 25) and regressed `RUST_1K` (`96.9` vs `100.6` TPS).
2. **110K-token Soft-KL DFlash2 distillation (Waves 106–107)**: Built full `TRC2` teacher-state dumper (`94.97%` argmax match) and bit-exact GPU `q4_0_ste` trainer; calibration loss dropped `2.521 → 2.114` nats, but held-out greedy `E[acc]` did not beat stock `dflash2_q4.q4iq` (`4.612` vs `4.635`). Stock weights retained.
3. **4-width verify grid `{2, 4, 6, 8}` (`B=2` CUDA graph)**: 0-DIFF PASS, but fixed per-step GPU/attention/PLE cost made `B=2` sub-optimal (`RUST_1K 130.1 → 115.1`, `CODE_1K 142.7 → 134.3`). Reverted.
4. **Cross-request persistent `ConfidenceVerifyPolicy`**: 0-DIFF PASS, but carrying `gamma` and `lat_ms` across unrelated prompts poisoned subsequent prompts (`RUST_1K 130.1 → 120.2`, `CODE_1K 142.7 → 124.5`). Per-request isolation retained.
5. **`_MM_HINT_NTA` + inner-loop block-ahead prefetch (`cpu_cold_moe.hpp`)**: Regressed `RUST_1K` (`130.1 → 127.7`) and broke 0-DIFF parity (`idx 137 / 184`). Reverted.
