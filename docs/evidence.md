# Evidence Ledger

Every performance claim in this repository maps to a checked-in JSON receipt under `benchmarks/`. Raw measurements are never edited after capture.

## Measurement Definitions

- **Decode (`dec_tps`)**: Generated tokens divided by decode interval; `n=3` suites report the median (and peak where noted).
- **Peak VRAM (`vram_peak_mib`, `vram_peak_pct`)**: Global device memory (`nvidia-smi` at 50 ms intervals during generation) divided by `16,303 MiB`. Includes Windows WDDM and desktop overhead.
- **Host RAM (`ram_peak_mib`)**: Process-tree RSS + system page-cache delta across the run. Cap: `<= 15,360 MiB` (`15.0 GiB`). Zero samples = unverified failure.
- **Parity (`nospec` vs `dflash2`)**: Token-by-token exact equality under `temperature=0, top_k=1` with residency frozen (`FREEZE_RESIDENCY`).
- **Release Gate (`release_gate.passed`)**: Fail-closed aggregate check exiting nonzero on any parity, cap, tool-calling, needle, or missing-telemetry failure.

## Active Receipts (Wave 108, Commits `b296539` / `8417300`)

| Receipt | Scope | Headline Verified Numbers | Caps & Gates |
| :--- | :--- | :--- | :--- |
| [`benchmarks/wave108_conf_adaptive_vt_n3.json`](../benchmarks/wave108_conf_adaptive_vt_n3.json) | Wave 108 full suite (`BW_CONF_SPEC=1`, `10850` VRAM cap, `15360` RAM cap, `12T`) | `VERBATIM_EDIT` **205.0** med / **236.5** pk (`acc 7.33`); `CODE_EDIT_1K` **168.3** / **177.7** (`41.5 step/s`); `CODE_1K` **142.7** / **148.8** (`41.5 step/s`); `RUST_1K` **130.1** / **137.1** (`42.8 step/s`); `REASONING_4K` **130.1** (`4,096` tok); `SUSTAINED_16K` **125.4** (`7,427` tok); `TOOL_CALLING` **102.8** | **0-DIFF PASS** (`RUST_1K 256/256`, `TOOL_CALLING 411/411`); Tool `5/5 PASS`; VRAM **59.4%** (`9,684 MiB`); RAM **13.14 GiB** (`13,453.7 MiB`); GPU **48.2–61.1%**; **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave108_occupied_sweep_128k.json`](../benchmarks/wave108_occupied_sweep_128k.json) | Wave 108 131K occupied-context sweep (`10850` VRAM cap, `12T`) | `occ_8k` `897.0` pf / `68.9` dec; `occ_32k` `898.9` / `84.8`; `occ_64k` `898.5` / `92.9`; `occ_96k` `899.4` / `80.4`; `occ_124k` `898.1` / `97.5`; `occ_112k_gen_16k` `899.0` pf / **116.7** dec (`16,368` gen, `131,056` total ctx) | **0-DIFF PASS**; **6/6 needle PASS**; VRAM **59.4%** (`9,684 MiB`); RAM **13.25 GiB** (`13,569.2 MiB`); **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave105_4row_m2_async_ple_n3.json`](../benchmarks/wave105_4row_m2_async_ple_n3.json) | Wave 105 baseline (4-row `MT∈{1,2}` + zero-barrier steal + async PLE) | `VERBATIM_EDIT` `190.4` / `216.9` pk; `CODE_1K` `122.7` / `129.0`; `CODE_EDIT_1K` `122.2` / `138.8`; `RUST_1K` `100.6` / `113.0`; `SUSTAINED_16K` `100.3` (`10,249` tok); `TOOL_CALLING` `98.7` | **0-DIFF PASS**; Tool `5/5 PASS`; VRAM **69.0%** (`11,256 MiB`); RAM **13.28 GiB** (`13,594 MiB`); **`RELEASE_GATE: PASS`** |
| [`benchmarks/wave63_llama_matched.json`](../benchmarks/wave63_llama_matched.json) | Matched `llama-server-sm120` baseline (`12T`, `-ot .ffn_.*_exps.=CPU`, `131K`) | `VERBATIM_EDIT` `42.6`; `CODE_EDIT_1K` `42.2`; `CODE_1K` `42.1`; `TOOL_CALLING` `42.7`; `RUST_1K` `41.6` | VRAM **75.8%** (`12,350 MiB`, exceeds 70% cap); RAM `19.6 GiB` |

## Paired Wave 108 A/B (`BW_CONF_SPEC=1` vs `BW_CONF_SPEC=0`)

Back-to-back on identical warm machine state (`n=3` on 1K suites, `12T`, `BW_VRAM_CAP_MB=10850`):

| Workload | `BW_CONF_SPEC=0` (Lagging EMA) | `BW_CONF_SPEC=1` (Wave 108) | Delta | Cold Storage I/O (`0 → 1`) |
| :--- | :---: | :---: | :---: | :---: |
| `RUST_1K` | `116.7` | **`130.1`** | **`+11.48%`** | `214.7 → 154.3 MB` (`-28.1%`) |
| `CODE_1K` | `137.4` | **`142.7`** | **`+3.86%`** | `156.7 → 144.4 MB` (`-7.9%`) |
| `CODE_EDIT_1K` | `147.3` | **`168.3`** | **`+14.26%`** | `175.5 → 147.2 MB` (`-16.1%`) |
| `VERBATIM_EDIT` | `212.6` | `205.0` (`236.5` pk) | `-3.57%` | `28.5 → 27.6 MB` |
| `TOOL_CALLING` | `112.6` | `102.8` (`5/5 PASS`) | `-8.70%` | `22.3 → 6.5 MB` |

## Historical Receipts (Progression)

- `benchmarks/wave101_all_b_graphs_4row_n3.json` — Wave 101: 100% per-layer CUDA graphs for `B ∈ {1,4,6,8}` + 4-row `M==1` Down (`VERBATIM_EDIT 197.4 / 215.3`, `RUST_1K 94.5`).
- `benchmarks/wave97_zerocopy_cold_d2h_n3.json` — Wave 97: zero-copy `cudaHostAllocMapped` D2H/H2D (`RUST_1K 73.3`, `VERBATIM_EDIT 143.7`).
- `benchmarks/wave91_occupied_sweep_vram10850.json` — Wave 91: initial 131K occupied-context sweep (`6/6` needle PASS, `112K→16K` at `60.3` dec).
- `benchmarks/wave66_parity_odirect.json` — Wave 66: first triple-cap + 0-DIFF greedy parity milestone (`RUST_1K 61.3`, `VERBATIM_EDIT 116.0`).

## Measurement Boundaries

1. **Single-machine workstation variance**: All runs execute on a live Windows/WSL2 host (RTX 5070 Ti + Core i7-14700F). WDDM background VRAM fluctuates by `~0.1–1.5 GiB`; `BW_VRAM_CAP_MB=10850` preserves headroom so global peak VRAM stays `<= 70%` (`9,684–11,367 MiB`).
2. **Cold vs warm OS cache**: `n=3` suites report medians to dampen trial-1 page-in variance; `TOOL_CALLING` and `SUSTAINED_16K` are single-trial (`n=1`).
3. **Prefill GPU util**: During dense 8K–124K prefill, GPU utilization legitimately approaches `98–99%`; the `<= 70%` mean GPU utilization cap applies to decode workloads.
