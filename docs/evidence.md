# Evidence Ledger

Every performance claim in this repository maps to a checked-in JSON receipt under `benchmarks/`. Raw measurements are never edited after capture.

## Measurement Definitions

- **Decode (`dec_tps`)**: Generated tokens divided by decode interval; `n=3` suites report the median (and peak where noted).
- **Peak VRAM (`vram_peak_mib`, `vram_peak_pct`)**: Global device memory (`nvidia-smi` at 50 ms intervals during generation) divided by `16,303 MiB`. Includes Windows WDDM and desktop overhead.
- **Host RAM (`ram_peak_mib`)**: Process-tree RSS + system page-cache delta across the run. Cap: `<= 15,360 MiB` (`15.0 GiB`). Zero samples = unverified failure.
- **Parity (`nospec` vs `dflash2`)**: Token-by-token exact equality under `temperature=0, top_k=1` with residency frozen (`FREEZE_RESIDENCY`).
- **Release Gate (`release_gate.passed`)**: Fail-closed aggregate check exiting nonzero on any parity, cap, tool-calling, needle, or missing-telemetry failure.

## Active Receipts (Wave 109, Commit `c5de07c`)

| Receipt | Scope | Headline Verified Numbers | Caps & Gates |
| :--- | :--- | :--- | :--- |
| [`benchmarks/wave109_lpt_ple_overlap_n3.json`](../benchmarks/wave109_lpt_ple_overlap_n3.json) | Wave 109 full suite (`BW_COLD_SCHED_LPT=1`, `BW_DECODE_PLE_OVERLAP=1`, `BW_CONF_SPEC=1`, `10850` VRAM cap, `15360` RAM cap, `12T`) | `VERBATIM_EDIT` **224.8** med / **252.3** pk (`acc 7.45`); `CODE_EDIT_1K` **155.7** / **183.0** pk; `CODE_1K` **140.5** / **150.1** pk (`45.2 step/s`); `RUST_1K` **132.7** / **134.1** pk (`43.1 step/s`); `CYBER_AUDIT_1K` **121.7** / **127.3** pk; `REASONING_4K` **135.7** (`4,096` tok); `SUSTAINED_16K` **120.2** (`5,627` tok); `TOOL_CALLING` **112.6** | **0-DIFF PASS** (`RUST_1K 256/256`, `TOOL_CALLING 411/411`); Tool `5/5 PASS`; VRAM **59.4%** (`9,684 MiB`); RAM **13.13 GiB** (`13,444.6 MiB`); GPU **51.2–65.6%**; **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave109_occupied_sweep_128k.json`](../benchmarks/wave109_occupied_sweep_128k.json) | Wave 109 131K occupied-context sweep (`10850` VRAM cap, `12T`) | `occ_8k` `890.9` pf / **87.9** dec; `occ_32k` `897.9` / **95.3**; `occ_64k` `900.1` / **95.0**; `occ_96k` `898.3` / **88.4**; `occ_124k` `898.6` / **109.0**; `occ_112k_gen_16k` `898.2` pf / **115.3** dec (`13,372` gen, `128,060` total ctx) | **0-DIFF PASS**; **6/6 needle PASS**; VRAM **59.4%** (`9,684 MiB`); RAM **13.20 GiB** (`13,518.9 MiB`); **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave108_conf_adaptive_vt_n3.json`](../benchmarks/wave108_conf_adaptive_vt_n3.json) | Wave 108 baseline (`BW_CONF_SPEC=1`, `LPT=0`, `PLE=0`, `10850` VRAM cap, `12T`) | `VERBATIM_EDIT` `205.0` / `236.5` pk; `CODE_EDIT_1K` `168.3` / `177.7`; `CODE_1K` `142.7` / `148.8`; `RUST_1K` `130.1` / `137.1`; `CYBER_AUDIT_1K` `112.6`; `REASONING_4K` `130.1`; `SUSTAINED_16K` `125.4` (`7,427` tok); `TOOL_CALLING` `102.8` | **0-DIFF PASS**; Tool `5/5 PASS`; VRAM **59.4%** (`9,684 MiB`); RAM **13.14 GiB** (`13,453.7 MiB`); **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave63_llama_matched.json`](../benchmarks/wave63_llama_matched.json) | Matched `llama-server-sm120` baseline (`12T`, `-ot .ffn_.*_exps.=CPU`, `131K`) | `VERBATIM_EDIT` `42.6`; `CODE_EDIT_1K` `42.2`; `CODE_1K` `42.1`; `TOOL_CALLING` `42.7`; `RUST_1K` `41.6` | VRAM **75.8%** (`12,350 MiB`, exceeds 70% cap); RAM `19.6 GiB` |

## Paired Wave 109 3-Way Ablation (`BW_COLD_SCHED_LPT` × `BW_DECODE_PLE_OVERLAP`)

Back-to-back on identical warm machine state (`n=3` median / peak, `12T`, `BW_VRAM_CAP_MB=10850`, `BW_CONF_SPEC=1`, all `RELEASE_GATE: PASS`):

| Workload | `LPT=0, PLE=0` (Wave 108) | `LPT=1, PLE=0` | `LPT=1, PLE=1` (Wave 109) | Combined Delta |
| :--- | :---: | :---: | :---: | :---: |
| `RUST_1K` | `121.9` (`128.7` pk) | `133.9` (`143.3` pk, `+9.8%`) | **`132.5`** (`136.4` pk) | **`+8.7%`** |
| `CODE_1K` | `137.3` (`142.5` pk) | `141.7` (`149.3` pk, `+3.2%`) | **`150.5`** (`157.0` pk) | **`+9.6%`** |
| `CODE_EDIT_1K` | `124.5` (`166.8` pk) | `137.8` (`146.9` pk, `+10.7%`) | **`168.6`** (`171.6` pk) | **`+35.4%`** |
| `VERBATIM_EDIT` | `179.8` (`228.4` pk) | `216.2` (`241.5` pk, `+20.2%`) | **`224.1`** (`251.0` pk) | **`+24.6%`** |

## Historical Receipts (Progression)

- `benchmarks/wave108_occupied_sweep_128k.json` — Wave 108 131K occupied sweep (`6/6` needle PASS, `8K` `68.9` → `124K` `97.5`, `112K→16K` `116.7` dec).
- `benchmarks/wave105_4row_m2_async_ple_n3.json` — Wave 105: canonical 4-row `MT∈{1,2}` + zero-barrier steal + async PLE (`VERBATIM_EDIT 190.4 / 216.9`, `RUST_1K 100.6`).
- `benchmarks/wave101_all_b_graphs_4row_n3.json` — Wave 101: 100% per-layer CUDA graphs for `B ∈ {1,4,6,8}` + 4-row `M==1` Down (`VERBATIM_EDIT 197.4 / 215.3`, `RUST_1K 94.5`).
- `benchmarks/wave97_zerocopy_cold_d2h_n3.json` — Wave 97: zero-copy `cudaHostAllocMapped` D2H/H2D (`RUST_1K 73.3`, `VERBATIM_EDIT 143.7`).
- `benchmarks/wave91_occupied_sweep_vram10850.json` — Wave 91: initial 131K occupied-context sweep (`6/6` needle PASS, `112K→16K` at `60.3` dec).
- `benchmarks/wave66_parity_odirect.json` — Wave 66: first triple-cap + 0-DIFF greedy parity milestone (`RUST_1K 61.3`, `VERBATIM_EDIT 116.0`).

## Measurement Boundaries

1. **Single-machine workstation variance**: All runs execute on a live Windows/WSL2 host (RTX 5070 Ti + Core i7-14700F). WDDM background VRAM fluctuates by `~0.1–1.5 GiB`; `BW_VRAM_CAP_MB=10850` preserves headroom so global peak VRAM stays `<= 70%` (`9,684–11,367 MiB`).
2. **Cold vs warm OS cache**: `n=3` suites report medians to dampen trial-1 page-in variance; `TOOL_CALLING` and `SUSTAINED_16K` are single-trial (`n=1`).
3. **Prefill GPU util**: During dense 8K–124K prefill, GPU utilization legitimately approaches `98–99%`; the `<= 70%` mean GPU utilization cap applies to decode workloads.
