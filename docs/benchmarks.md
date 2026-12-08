# RTX 5070 Ti Benchmark & Verification Ledger

Every figure below is backed by raw JSON under `benchmarks/wave*.json`. Runs use `temp=0`, `enable_thinking=false`, and committed output tokens only (`decode` = server `predicted_per_second`, `wall` = `predicted_n / wall_seconds`).

## Wave Progression (`RUST_1K` & `CODE_EDIT_1K`)

| Wave | Model / Config | Context | `RUST_1K` Decode (Wall) | `CODE_EDIT_1K` Decode (Wall) | `nvidia-smi` Total | Power | Raw Data |
|---|---|---:|---:|---:|---:|---:|---|
| Ref | **Basalt `v0.7.1`** (`NVFP4.basalt`, `spec=8`, `q4_0` KV, `+8.0 GiB` RAM) | 256K | **253.90 (243.46)** | **348.20 (322.97)** | 15,631 MiB | 186.1 W | `wave18_basalt_v071_256k.json` |
| Ref | **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.70 (97.54) | 140.30 (105.90) | 15,184 MiB | 175.2 W | — |
| Base | `Q4_K_M` (`-ncmoe 40 --moe-cache-mib 10240`, no draft) | 128K | 71.01 | 69.48 | 15,509 MiB | 124.7 W | `wave1c` |
| 1C | `NVFP4-Q2K` (`-ncmoe 0`, no draft) | 128K | 138.67 | 138.39 | 14,664 MiB | 146.2 W | `wave1c_sm120_nvfp4.json` |
| 3B | `NVFP4-Q2K` + DF2 `Q4_0` (SM120 MMQ crossovers) | 128K | 158.22 (148.50) | 198.82 (190.94) | 15,133 MiB | 161.3 W | `wave3b_sm120_prof_and_mmq.json` |
| 3B | `NVFP4-Q2K` + DF2 `Q4_0` (`KV_RES=65536`) | 256K | 156.86 | 180.23 | 15,233 MiB | 162.0 W | `wave3b_sm120_prof_and_mmq.json` |
| 6 | `L4-Fast-NVFP4` + DF2 `Q4_0` (`MMID_MAX=4`) | 256K | 153.08 (142.56) | 201.89 (188.09) | 12,051 MiB | 163.2 W | `wave6_l4_200_and_sub10g.json` |
| 9 | `GSQ-RCO-IQ2_S` + Native MTP (`n_max=4`) | 256K | 204.49 (186.55) | 218.09 (207.56) | 15,523 MiB | 182.1 W | `wave9_mtp_depth_sweep.json` |
| 9 | `GSQ-RCO-IQ2_S` + Native MTP (`n_max=5`) | 256K | 199.86 (184.12) | 230.09 (218.40) | 15,531 MiB | 182.6 W | `wave9_mtp_depth_sweep.json` |
| 10B | `GSQ-RCO-IQ2_S` + MTP (`n_max=4`, `MMID_MAX=0`) | 256K | 199.83 (185.42) | 235.04 (224.34) | 14,785 MiB | 184.3 W | `wave10b_mmid_ablation.json` |
| 11 | `GSQ-RCO-IQ2_S` + MTP (`n_max=5`, `MMID_MAX=0`, **`-bs`**) | 256K | 196.24 (181.38) | 246.85 (232.22) | 14,891 MiB | 189.4 W | `wave11_mtp_turbo.json` |
| 12 | `GSQ-RCO-IQ2_S` + MTP (`n_max=5`, `-bs`, **FlashHead 32**) | 256K | 183.77 (169.87) | 259.76 (245.20) | 15,163 MiB | 193.9 W | `wave12_sub10g_flashhead.json` |
| 13 | **`GSQ-RCO-Sub10G-MTP`** + MTP (`n_max=4`, `-bs`, FH32) | 256K | **208.91 (188.46)** | 268.18 (244.13) | 12,583 MiB | 184.3 W | `wave13_fh_and_sub10g.json` |
| 14 | **`GSQ-RCO-Sub10G-MTP`** (`-b 512 -ub 256`, `n_max=4`, FH32) | 256K | 186.36 (170.00) | **270.62 (246.93)** | 12,606 MiB | 174.7 W | `wave14_sub10g_270tps.json` |
| 15 | **`GSQ-RCO-Sub10G-MTP`** Strict `<10 GB` (`-ncmoe 8`, FH32) | 256K | 132.91 (123.23) | 168.11 (155.89) | 11,471 MiB | 137.6 W | `wave15_strict_sub10g.json` |
| 16B | **`GSQ-RCO-Sub10G-MTP`** (`LLAMA_MTP_N_CTX=8192`, `Q8_0` MMQ, `-ncmoe 0`) | 256K | **219.55 (199.51)** | 267.34 (246.34) | **11,784 MiB** | 175.1 W | `wave16b_allmmq_sub10g.json` |
| 17 | **`GSQ-RCO-Sub10G-MTP`** Strict `<10 GB` (`-ncmoe 3`, `MTP_CTX=8K`, `Q8_0` MMQ) | 256K | 148.18 (137.72) | **226.15 (207.58)** | **11,435 MiB** | 159.6 W | `wave17_strict_nc2_sub10g.json` |
| 19B | **`GSQ-RCO-Sub10G-MTP`** + **DFlash2 `hc_mix` fix** (`Q8_0`, FH32 / no-FH) | 256K | 217.34 (197.24) | **315.33 (285.16)** | 12,665 MiB | 172.5 W | `wave19b_df2_hcmix.json` (2K: **316.97 / 304.62 wall**) |
| 20 | **`GSQ-RCO-Sub10G-MTP`** + **DFlash2 `hc_mix` + `all-MMQ`** (`-ncmoe 0`) | 256K | **230.59 (210.00)** | 302.50 (275.45) | 12,657 MiB | 171.9 W | `wave20_df2_350tps_push.json` |
| 20 | **`GSQ-RCO-IQ2_S`** + **DFlash2 `hc_mix` + `all-MMQ`** (`-ncmoe 0`) | 256K | 208.14 (191.74) | **310.58 (290.16)** | 14,885 MiB | 176.3 W | `wave20_df2_350tps_push.json` (`dl=5.04`, 2K: **309.98 / 300.98 wall**) |

## Long-Context NIAH & Sustained Generation (`GSQ-RCO-Sub10G-MTP`)

- **Occupied NIAH (`wave14_verify_sub10g.json`):**
  - `8K` (`7,859` prompt tok): `pp = 963.34 tok/s`, `tg = 102.49 tok/s` — **PASS** (`SAPPHIRE-7419`)
  - `32K` (`31,846` prompt tok): `pp = 782.60 tok/s`, `tg = 123.31 tok/s` — **PASS** (`COBALT-8832`)
  - `64K` (`63,946` prompt tok): `pp = 403.94 tok/s`, `tg = 121.98 tok/s` — **PASS** (`OBSIDIAN-5194`)
- **Sustained 2,048-Token Generation (Rust async B+Tree + WAL + MVCC):**
  - **`225.44 tok/s`** decode (**`210.07 tok/s`** wall-clock, `66.6%` acceptance over 2,048 tokens)
- **Core Quality Suite (`benchmarks/quality/prompts.json`, `wave15_strict_sub10g.json`):**
  - `coding/merge_sorted`: PASS (`266.81 tok/s`) · `math/average_speed`: PASS (`284.50 tok/s`) · `tool/weather_paris`: PASS (`177.03 tok/s`) · `structured/person`: PASS (`233.76 tok/s`)

| 21B | **`GSQ-RCO-Sub10G-MTP`** + DF2 `hc_mix` (`-t 8`, RAM-warmed PLE) | 256K | 212.10 (196.86) | **323.16 (295.48)** | 12,706 MiB | 172.7 W | `wave21b_ram_warmed.json` (2K: 307.35 / 296.01 wall) |
| 21B | **`GSQ-RCO-IQ2_S`** + DF2 `hc_mix` (`-t 8`, RAM-warmed PLE) | 256K | **224.56 (206.33)** | 284.81 (264.57) | 14,927 MiB | 172.5 W | `wave21b_ram_warmed.json` (2K: **328.58 / 315.95 wall**, `dl=5.31`) |
