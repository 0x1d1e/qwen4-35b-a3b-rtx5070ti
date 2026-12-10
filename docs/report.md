# Fitting a 30.6 GiB MoE Model Inside 11.1 GiB VRAM at 252 tok/s

`Qwen4-35B-A3B-Cyber-Q4_K_M` is a 35B-parameter sparse MoE model (40 layers, 256 routed experts per layer, top-8 active) totaling **30.62 GiB** on disk. Running it on a single 16 GB RTX 5070 Ti under Windows/WSL2 while reserving 30% of VRAM and >30 GiB of host RAM for desktop apps imposes a three-way budget:

- **VRAM <= 11.14 GiB** (`11,412 MiB` global including WDDM overhead)
- **Host RAM <= 15.0 GiB** (`15,360 MiB` process tree + OS page-cache delta)
- **CPU <= 12 cores** on an Intel Core i7-14700F (`8P + 12E`)

At Wave 66—our first run satisfying all three caps at 0-DIFF greedy parity—`RUST_1K` decoded at `61.3 tok/s` and `VERBATIM_EDIT` at `116.0 tok/s`. By Wave 109 (`c5de07c`), those same workloads reach **132.7 tok/s** (`134.1` peak) and **224.8 tok/s** (**252.3** peak), `CODE_EDIT_1K` peaks at **183.0 tok/s**, `TOOL_CALLING` reaches **112.6 tok/s** (`5/5 PASS`), and occupied-context decode reaches **87.9–109.0 tok/s** across `8K–124K` (**115.3 tok/s** sustained at `112K→128K`)—all without lowering quantization, breaking 0-DIFF parity, or exceeding any cap.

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
├── Host DDR5 RAM (13.13–13.20 GiB peak / 15.0 GiB cap)
│   └── Cold Routed Experts (~59%)                   ~9.98 GiB  (pinned AVX-VNNI zero-copy)
└── NVMe SSD (O_DIRECT, zero OS page-cache bloat)
    ├── PLE N-gram Table (per_layer_token_embd)      10.73 GiB  (20 MiB lock-free RAM cache + L0 overlap)
    └── Token Embeddings (token_embd)                 0.95 GiB  (16 MiB lock-free RAM cache)
```

---

## 2. Per-Step Execution Pipeline

Every speculative decode step drafts 7 tokens on GPU (`graph_df_draft`), reads exact post-selector top-16 softmax probabilities over zero-copy `PinnedStepIO::df_probs[8]`, picks the optimal graph-covered verify width `vt ∈ {4, 6, 8}` via `bw_contract::ConfidenceVerifyPolicy`, overlaps decode PLE lookup behind Layer-0 GPU execution (`BW_DECODE_PLE_OVERLAP=1`), and executes 40 overlapped GPU+CPU layers with LPT-ordered pipelined cold-MoE tile stealing (`bw_contract::ColdSchedulePolicy`):

```text
[GPU Stream: Blackwell sm_120a]                    [CPU Pool: 12T Sysfs-Pinned AVX-VNNI]
   │                                                  │
   ├─ graph_df_draft (DFlash2 Q4_0)                   │
   │   └─ k_df_selector_greedy_iq ──(df_probs[7])────▶├─ ConfidenceVerifyPolicy → vt ∈ {4,6,8}
   │                                                  │
   ├─ g_l_pre[b][l] (CUDA Graph, canonical helper)    │  (Layer 0: cpu_ple_compute_host overlapped)
   │   ├─ Attention / GDN + Router                    │  (persistent grow-only 8P+4E spin pool)
   │   └─ k_mirror_cold_d2h ──(zero-copy D2H)────────▶├─ ColdSchedulePolicy: LPT sort + 16-tile steal
   │                                                  │   ├─ 4-row zero-spill AVX-VNNI (MT ∈ {1,2})
   ├─ g_l_moe[b][l] (CUDA Graph, canonical helper)    │   ├─ Inline AVX2 Q8 quant on last GU tile
   │   ├─ Hot Experts (GDDR7 INT8-TC)                 │   └─ Zero-barrier transition into DN tiles
   │   └─ (overlapped with CPU cold MoE)              │
   ├─ k_hc_combine_cvec_norm_q8 ◀─(zero-copy H2D)─────┴─ AVX2 deterministic per-token reduction
   │   (fuses cold sum via 64-bit slot bitmask)
```

---

## 3. Five Bottleneck Regimes (Waves 66 → 109)

Profiling every layer (`BW_PROFILE_LAYERS=1`, `BW_PROFILE_ROOFLINE=1`) exposed five distinct regimes.

| Wave | Commit | Mechanism | `RUST_1K` | `CODE_1K` | `CODE_EDIT_1K` | `VERBATIM_EDIT` | `TOOL` | `SUST_16K` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 66 | `wave66` | 0-DIFF parity + `O_DIRECT` PLE | 61.3 | 71.4 | — | 116.0 | 55.4 | — |
| 91 | `532b006` | `10850 MiB` cap + 131K sweep | 69.9 | 73.5 | 86.1 | 136.2 | 62.9 | 65.8 |
| 97 | `050293c` | Zero-copy `cudaHostAllocMapped` D2H/H2D | 73.3 | 82.8 | 93.5 | 143.7 | 74.6 | 82.0 |
| 101 | `89dfd99` | Graphs `B={1,4,6,8}` + 4-row `M==1` Down | 94.5 | 117.1 | 145.3 | 197.4 (`215.3` pk) | 102.7 | 96.3 |
| 105 | `349b962` | Canonical 4-row `MT∈{1,2}` + zero-barrier steal + async PLE | 100.6 | 122.7 | 122.2 | 190.4 (`216.9` pk) | 98.7 | 100.3 |
| 108 | `b296539` | Confidence-gated per-step `vt ∈ {4,6,8}` (`df_probs[7]`) | 130.1 | 142.7 | 168.3 | 205.0 (`236.5` pk) | 102.8 | 125.4 |
| **109** | **`c5de07c`** | **LPT pipelined cold-MoE (`ColdSchedulePolicy`) + L0 PLE overlap** | **132.7** | **140.5 (`150.1` pk)** | **155.7 (`183.0` pk)** | **224.8 (`252.3` pk)** | **112.6** | **120.2** |

*All numbers are median decode tok/s (`n=3` on 1K suites, `n=1` on `TOOL` and `SUST_16K`).*

### Regime A: Host-Device Synchronization & Copy Overhead (Waves 94–98)
- **Zero-copy mapped host buffers (Waves 96–97)**: Moving `h_cold_packed` and cold activation mirrors to `cudaHostAllocMapped` eliminated 80 explicit `cudaMemcpyAsync` calls per step.
- **CPU-side deterministic reduction (Wave 98)**: Reducing cold expert outputs per token on CPU before GPU combine cut H2D PCIe payload by `4.4×` while keeping exact deterministic FP32 summation order.

### Regime B: CPU Cold MoE DDR5 & Heterogeneous Load Imbalance (Waves 99–105)
- **Physical core topology (`8P + 4E`)**: Sysfs-discovered physical cores (`69.00 GB/s`) beat `8P + 4SMT` (`61.09 GB/s`) by `+12.9%`.
- **Zero-barrier work-stealing + 4-row `MT ∈ {1,2}` AVX-VNNI (Waves 100–105)**: Lock-free atomic tile stealing eliminated P-core stalls waiting on E-cores; 4-row zero-spill AVX-VNNI halved activation loads for both `M==1` and `M==2`; async Layer-0 PLE prefetch overlapped NVMe reads with prefill.

### Regime C: Architecture & Verification Hardening (Wave 102)
- **DDD + Pragmatic Refactor (`d05c466`)**: Unified eager and CUDA-Graph execution around single canonical layer helpers (`run_layer_pre_canonical`, `run_layer_moe_canonical`), centralized budget/state invariants in `engine_contracts.hpp`, enforced fail-closed `RELEASE_GATE` (rejecting missing telemetry, parity diffs, or cap breaches), and added bounded deadlines to `serve_q4km.py`.

### Regime D: Wasted Speculative Verify Width on Low-Confidence Steps (Wave 108)
- **Bottleneck**: Legacy adaptive speculation relied on a lagging acceptance EMA across prior steps, forcing `B=8` verify (`943 MB` cold DDR5 read, `42.5 ms`) even when the current draft block had low confidence on token 1–2.
- **Causal mechanism**: `k_df_selector_greedy_iq` emits 7 post-selector top-16 softmax probabilities (`28 B`) into zero-copy `PinnedStepIO::df_probs` at 0 extra kernels and 0 extra VRAM. `bw_contract::ConfidenceVerifyPolicy` evaluates `E[acc | vt] / lat_ms[vt]` with online-calibrated `q_s = p_s^gamma` and selects `vt ∈ {4, 6, 8}` *before* target verification.

### Regime E: `8P + 4E` Coarse-Expert Straggler Tail & Unoverlapped Decode PLE (Wave 109)
- **Bottleneck**: Live layer profiling (`BW_PROFILE_LAYERS=1`) showed cold AVX-VNNI achieving only `45.5 GB/s` (`13.22 ms/step`) against `69.0 GB/s` DDR5 peak, plus `1.79 ms/step` unoverlapped decode PLE. Whenever a layer hit `n_groups >= 12` (common at `B ∈ {6, 8}`), the legacy `mode == 0` path fell back to coarse 1-expert-per-thread dispatch: an E-core assigned a multi-token expert (`M >= 2`) created a `19.5%–73.1%` straggler tail (`36.0–50.8 GB/s` vs `59.9–62.3 GB/s` in standalone `270 MB` microbenchmarks).
- **Causal mechanism**: `bw_contract::ColdSchedulePolicy` (`BW_COLD_SCHED_LPT=1`) applies LPT ordering (descending token count `M`) and enables zero-barrier pipelined 16-tile GU→DN work-stealing across all multi-thread layers (`n_groups <= 128`), keeping FP32 math bit-identical. Simultaneously, `BW_DECODE_PLE_OVERLAP=1` runs `cpu_ple_compute_host()` immediately after launching Layer-0 GPU work (`g_l_pre[0]` + `g_l_moe[0]`), hiding decode PLE lookup behind Layer-0 GPU execution.
- **Measured result**: Paired 3-way ablation (`n=3` median) confirmed additive gains across all four coding/edit suites (`RUST_1K +8.7%`, `CODE_1K +9.6%`, `CODE_EDIT_1K +35.4%`, `VERBATIM_EDIT +24.6%`); full certified runs pushed `VERBATIM_EDIT` to **224.8 med / 252.3 pk (`5.28×`)**, `TOOL_CALLING` to **112.6 (`5/5 PASS`)**, `CYBER_AUDIT_1K` to **121.7**, `REASONING_4K` to **135.7**, and occupied-context `8K–124K` decode up **`+2.3%` to `+27.6%`** (`87.9–109.0 tok/s`).

---

## 4. Negative Results (Rejected Fail-Closed)

1. **`BW_GPU_COLD_PCT=20`**: Failed 0-DIFF greedy parity (`RUST_1K` idx 7, `TOOL_CALLING` idx 25) and regressed `RUST_1K` (`96.9` vs `100.6` TPS).
2. **110K-token Soft-KL DFlash2 distillation (Waves 106–107)**: Built full `TRC2` teacher-state dumper (`94.97%` argmax match) and bit-exact GPU `q4_0_ste` trainer; calibration loss dropped `2.521 → 2.114` nats, but held-out greedy `E[acc]` did not beat stock `dflash2_q4.q4iq` (`4.612` vs `4.635`). Stock weights retained.
3. **4-width verify grid `{2, 4, 6, 8}` (`B=2` CUDA graph)**: 0-DIFF PASS, but fixed per-step GPU/attention/PLE cost made `B=2` sub-optimal (`RUST_1K 130.1 → 115.1`, `CODE_1K 142.7 → 134.3`). Reverted.
4. **Cross-request persistent `ConfidenceVerifyPolicy`**: 0-DIFF PASS, but carrying `gamma` and `lat_ms` across unrelated prompts poisoned subsequent prompts (`RUST_1K 130.1 → 120.2`, `CODE_1K 142.7 → 124.5`). Per-request isolation retained.
5. **`_MM_HINT_NTA` + inner-loop block-ahead prefetch (`cpu_cold_moe.hpp`)**: Regressed `RUST_1K` (`130.1 → 127.7`) and broke 0-DIFF parity (`idx 137 / 184`). Reverted.
6. **`QWEN4_PF_CHUNK > 512` (768/1024)**: `h_ple_emb_tmp` is fixed at 512 tokens and larger prefill scratch steals `~125` hot VRAM experts (`3078 → 2953`) from decode under `BW_VRAM_CAP_MB=10850`. Rejected.
