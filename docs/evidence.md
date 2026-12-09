# Evidence Ledger

Every performance claim in this repository maps to a checked-in JSON receipt under `benchmarks/`. Raw measurements are never edited after capture.

## Measurement Definitions

- **Decode (`dec_tps`)**: Generated tokens divided by decode interval; `n=3` suites report the median (and peak where noted).
- **Peak VRAM (`vram_peak_mib`, `vram_peak_pct`)**: Global device memory (`nvidia-smi` at 50 ms intervals during generation) divided by `16,303 MiB`. Includes Windows WDDM and desktop overhead.
- **Host RAM (`ram_peak_mib`)**: Process-tree RSS + system page-cache delta across the run. Cap: `<= 15,360 MiB` (`15.0 GiB`).
- **Parity (`nospec` vs `dflash2`)**: Token-by-token exact equality under `temperature=0, top_k=1` with residency frozen (`FREEZE_RESIDENCY`).

## Active Receipts (Wave 101, Commit `89dfd99`)

| Receipt | Scope | Headline Verified Numbers | Caps & Gates |
| :--- | :--- | :--- | :--- |
| [`benchmarks/wave101_all_b_graphs_4row_n3.json`](../benchmarks/wave101_all_b_graphs_4row_n3.json) | Wave 101 full suite (`10850` VRAM cap, `15360` RAM cap, `12T`) | `VERBATIM_EDIT` **197.4** med / **215.3** pk (`acc 7.58`); `CODE_EDIT_1K` **145.3** / **157.3** (`acc 4.74`); `CODE_1K` **117.1** / **128.6** (`38.4 step/s`); `TOOL_CALLING` **102.7**; `SUSTAINED_16K` **96.3** (`6,621` tok); `RUST_1K` **94.5** / **110.5** | **0-DIFF PASS** (`RUST_1K 256/256`, `TOOL_CALLING 409/409`); Tool `5/5 PASS`; VRAM **69.7%** (`11,367 MiB`); RAM **13.26 GiB** (`13,575.7 MiB`); GPU **49.0–53.6%** |
| [`benchmarks/wave91_occupied_sweep_vram10850.json`](../benchmarks/wave91_occupied_sweep_vram10850.json) | 131K occupied context sweep (`10850` VRAM cap, `12T`) | `occ_8k` `882.3` pf / `44.8` dec; `occ_32k` `884.9` / `47.4`; `occ_64k` `886.1` / `47.0`; `occ_96k` `887.1` / `46.7`; `occ_124k` `887.5` / `49.7`; `occ_112k_gen_16k` `887.8` pf / `60.3` dec (`2,766` gen) | **6/6 needle PASS**; VRAM **69.5%** (`11,323 MiB`); RAM **13.67 GiB** (`14,000.3 MiB`) |
| [`benchmarks/wave63_llama_matched.json`](../benchmarks/wave63_llama_matched.json) | Matched `llama-server-sm120` baseline (`-t 12`, identical prompts) | `RUST_1K` `41.6`; `CODE_1K` `42.1`; `CODE_EDIT_1K` `42.2`; `VERBATIM_EDIT` `42.6`; `TOOL_CALLING` `42.7` (`5/5 PASS`) | VRAM **75.4–75.9%** (`12,297–12,376 MiB`, exceeds 70% cap); GPU **27.0–31.3%** |

## Wave Progression Receipts (Waves 66–100)

| Wave | Commit | Receipt | `RUST_1K` | `CODE_1K` | `CODE_EDIT_1K` | `VERBATIM_EDIT` | `TOOL` | `SUST_16K` | VRAM / RAM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 66 | — | [`wave66_parity_odirect.json`](../benchmarks/wave66_parity_odirect.json) | 61.3 | 71.4 | — | 116.0 | 55.4 | — | 68.1% / 14.46 GiB |
| 94 | `6b5ab2e` | [`wave94_spin50k_n3.json`](../benchmarks/wave94_spin50k_n3.json) | 67.5 | 72.4 | 81.6 | 136.6 | 72.8 | — | 69.4% / 13.20 GiB |
| 95 | `31dd80d` | [`wave95_avx2_q8_n3.json`](../benchmarks/wave95_avx2_q8_n3.json) | 67.1 | 77.3 | 71.0 | 133.8 | 71.8 | 66.7 | 69.5% / 13.31 GiB |
| 96 | `3083f79` | [`wave96_zerocopy_cold_h2d_n3.json`](../benchmarks/wave96_zerocopy_cold_h2d_n3.json) | 70.6 | 84.8 | 92.2 | 146.7 | 73.5 | 63.8 | 69.5% / 13.28 GiB |
| 97 | `050293c` | [`wave97_zerocopy_cold_d2h_n3.json`](../benchmarks/wave97_zerocopy_cold_d2h_n3.json) | 73.3 | 82.8 | 93.5 | 143.7 | 74.6 | 82.0 | 69.5% / 13.28 GiB |
| 98 | `2be8f38` | [`wave98_fused_cold_reduce_n3.json`](../benchmarks/wave98_fused_cold_reduce_n3.json) | 75.1 | 79.8 | 90.6 | 150.4 | 73.3 | 72.4 | 69.5% / 13.25 GiB |
| 99 | `2c6a31a` | [`wave99_layer_graphs_12phys_n3.json`](../benchmarks/wave99_layer_graphs_12phys_n3.json) | 78.9 | 93.3 | 107.4 | 182.1 | 83.8 | 78.2 | 69.6% / 13.30 GiB |
| 100 | `9d9ba92` | [`wave100_steal_fused_m2_n3.json`](../benchmarks/wave100_steal_fused_m2_n3.json) | 85.5 | 104.7 | 101.3 | 178.3 (`206.2` pk) | 88.5 | 94.9 | 69.6% / 13.25 GiB |

## Historical Archives

Pre-Wave 63 artifacts (including retired 256K context runs and uncapped 95.8% VRAM baselines) remain untouched in `benchmarks/` and git history (`96938f1a` for Waves 1–54). They are excluded from active comparisons because they do not satisfy the triple-cap contract.
