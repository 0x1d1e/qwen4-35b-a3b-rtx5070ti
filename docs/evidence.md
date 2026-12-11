# Evidence Ledger

Every performance and correctness claim in this repository maps to an immutable JSON receipt in `benchmarks/`. Raw measurements are never edited after capture.

---

## 1. Unified `zako` Engine (Wave 22, Commit `a39be93`)

Receipt: [`benchmarks/wave22_zako_unified.json`](../benchmarks/wave22_zako_unified.json)

| Track / Workload | Pure Decode | E2E Decode | Prefill (GPU / E2E) | MoE VRAM Hit | NVML VRAM | GPU Util | Host RSS | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LAMQ · Coding 256-tok** (`262K` arch) | **87.77 tok/s** (`91.02` peak) | **82.06 tok/s** | 72.1 tok/s (`45` tok) | 92.8% | 10,960 MiB (**67.23%**) | **51.39%** | **4.34 GiB** | **ALL_PASS** |
| **LAMQ · 2K Prefill + 64 dec** | 67.67 tok/s | 52.85 tok/s | **352.4** / 341.3 tok/s | **97.4%** | 10,962 MiB (**67.24%**) | ≤ 70% | **4.28 GiB** | **ALL_PASS** |
| **LAMQ · 8K Prefill + 64 dec** | 72.48 tok/s | 55.54 tok/s | **322.1** / 318.4 tok/s | **98.0%** | 10,962 MiB (**67.24%**) | ≤ 70% | **4.39 GiB** | **ALL_PASS** |
| **Cyber · Greedy Nospec** (`131K` arch) | **65.4 tok/s** | 65.4 tok/s | 119.9 tok/s | — | 10,232 MiB (**62.76%**) | **20.56%** | **12.10 GiB** | **ALL_PASS** |
| **Cyber · DFlash2 Spec** (`4.714` acc) | **130.6 tok/s** | 130.6 tok/s | 130.3 tok/s | — | 10,232 MiB (**62.76%**) | **20.56%** | **12.10 GiB** | **64/64 0-DIFF** |

---

## 2. Historical Milestones Across All 4 Eras (Commits #1 → #135)

### Era IV — LookAtMyQuant-14.7GB (`262,144` ctx / `32,768` gen)
| Wave | Commit | Milestone | Key Metric | Receipt |
| :---: | :---: | :--- | :--- | :--- |
| W0–2 | `f20cace` | Hybrid GDDR7+UVA Python/Triton baseline | 44.78 tok/s dec @ 68.6% VRAM, 13.46 GiB RSS | `benchmarks/wave2_lamq_cuda_fwht.json` |
| W3–6 | `2165384` | 70-SM tuned + hot-149 residency | 51.81 tok/s dec | `benchmarks/wave3_lamq_70sm_tuned.json` |
| W16 | `51c89ee` | 1-sync shared grouper + BF16 dense prefill | **1,109.5 tok/s** @ 2K, **1,073.6** @ 32K | `benchmarks/wave16_1k_prefill_hunt.json` |
| W17 | `9baeb68` | **64K NIAH Torture** | 1,034.8 pf, **100% recall** @ 32.7K, 25.39 dec | `benchmarks/wave17_64k_torture.json` |
| W18 | `a481591` | **128K NIAH Torture** | 981.0 pf, **100% recall** @ 65.5K, 24.74 dec | `benchmarks/wave18_128k_torture.json` |
| W19 | `183dba1` | **Full 256K (`262,144`) NIAH Torture** | **905.7 pf** (`289.3s`), **100% recall** @ 131K, 21.81 dec | `benchmarks/wave19_256k_torture.json` |
| W20 | `481c30d` | Zero-VRAM adaptive swapper (Python) | 57.49 uncapped / 50.86 strict-cap dec | `benchmarks/wave20_decode_squeeze.json` |
| W21 | `3a108c6` | Standalone zero-PyTorch native `sm_120a` | **85.43 tok/s** pure / 77.13 e2e @ 5.09 GiB RSS | `benchmarks/wave21_blackwell_lamq_native.json` |
| **W22** | **`a39be93`** | **Unified `zako` (dual-stream + BF16 TC MoE)** | **87.77 pure (`91.02` peak) / 82.06 e2e, 352.4 pf** | `benchmarks/wave22_zako_unified.json` |

### Era III — Cyber `Q4_K_M` (`30.62 GiB`, `131,072` ctx / `16,384` gen)
| Wave | Commit | Milestone | Key Metric | Receipt |
| :---: | :---: | :--- | :--- | :--- |
| W66 | `aea7914` | First strict-cap `O_DIRECT` + `0-DIFF` pass | 61.3 `RUST_1K` / 116.0 `VERBATIM_EDIT` | `benchmarks/wave66_*.json` |
| W85–91 | `532b006` | Zero-NVMe @ `10,850 MiB` + 131K occupied | 6/6 needle PASS, 152.2 peak verbatim | `benchmarks/wave91_*.json` |
| W99–101 | `89dfd99` | Per-layer CUDA graphs (`-920` launches) + `8P+4E` | 206.2 peak verbatim, 104.7 `CODE_1K` | `benchmarks/wave101_all_b_graphs_4row_n3.json` |
| W102 | `d05c466` | DDD + Pragmatic refactor & fail-closed gate | Canonical eager/graph + sysfs topology | `benchmarks/wave102_ddd_refactor_n3.json` |
| W108–109 | `c5de07c` | Confidence-gated `vt∈{4,6,8}` + LPT + PLE overlap | **252.3 peak** (`224.8` med) verbatim, **115.3** @ `112K→128K` | `benchmarks/wave109_lpt_ple_overlap_n3.json` |
| W114–118 | `bf12923` | Dynamic 256-tok paged KV + multi-slot prefill | **228 tok/s** agg (`B=8`) @ 59.5% VRAM, **853 pf** | `benchmarks/wave117_multislot_stage_prefill.json` |

### Era I & II — `llama.cpp` SM 12.0 & `qwen4_fast` Frontier (Sub-10G Quants)
| Wave | Commit | Milestone | Key Metric | Receipt |
| :---: | :---: | :--- | :--- | :--- |
| W1–15 | `a6b1ffe` | NVFP4/IQ2 MMQ + Native MTP + FlashHead | 270.62 tok/s (`Sub10G-MTP`), 64K NIAH PASS | `benchmarks/wave14_sub10g_270tps.json` |
| W32–37 | `54998c4` | Zero-sync H2D ring + `y_q8_1` reg hoist (`rpb=4`) | 360.9 `CODE_EDIT_1K` / 555.5 verbatim | `benchmarks/wave32_37_baremetal_audit.json` |
| W41–51 | `a66d4d4` | `qwen4_fast` SM 12.0 + 248K NIAH + adaptive copy | **424.5** `CODE_EDIT_1K`, **657.4** verbatim, **248K PASS** | `benchmarks/wave51_adaptive_spec_5trial_128k.json` |

---

## 3. Falsified & Rejected Hypotheses Ledger

Science requires recording what *failed*:
- **8-warp SMEM `q8_1_reg` hoist (`8111f03`, Wave 43)**: Regressed `-2.7 tok/s` due to register pressure → reverted.
- **L2 Persistence Arena + Streaming bypass (`b4d089c`, Wave 44)**: Net-flat (`423.7` vs `424.5 tok/s`) → reverted.
- **Persistent-CTA MoE (`6ff6183`, Wave 49)**: Regressed `-10 tok/s` vs dynamic SM scheduling → reverted.
- **Inter-layer `l+2` async prefetch (`6d3670f` → `6b7aca3`, Waves 87–89)**: PCIe contention hurt steady-state → reverted in favor of `10,850 MiB` static residency.
- **Tree speculation & 4-width verify grid (`techniques/rejected-tree-spec-and-4width-verify-grid.md`)**: Overhead exceeded acceptance gains → rejected.
- **2M-token DFlash2 Top-K Soft-KL Distillation (`270cc0f`, Wave 112)**: Regressed coding acceptance rate vs stock DFlash2 Q4_0 → rejected fail-closed (`techniques/rejected-dflash2-soft-kl-distillation.md`).
