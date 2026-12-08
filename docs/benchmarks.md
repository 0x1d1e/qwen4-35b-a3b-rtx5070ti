# RTX 5070 Ti Benchmark & Verification Ledger

All measurements were collected on one **NVIDIA GeForce RTX 5070 Ti 16GB** (`sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300 W TDP), Intel Core i7-14700F (builds capped at `-j12`), 48 GB RAM, WSL2 Linux 6.18. Runs use `temp=0`, `enable_thinking=false`, and committed output tokens only (`decode` = engine decode throughput, `wall` = `output_tokens / wall_seconds`).

> **VRAM Accounting Convention:** `Process VRAM` is measured via live `before`/`after` `nvidia-smi` delta in `MiB` and `GiB` (`1 GiB = 1024 MiB`), with zero hardcoded desktop offsets.

---

## 1. End-to-End Engine & Wave Progression (`RUST_1K`, `CODE_EDIT_1K`, `SUSTAINED_2K`)

| Wave / Commit | Engine & Configuration | Context | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | `SUSTAINED_2K` (Wall) | Process VRAM | Power | Raw Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 40 (`94e7d84`)** | **`qwen4_fast_iq` + `IQ1_S` fix** (`Sub10G-MTP`, `BF16` `embed_tokens` in UVA, **DFlash2 `Q8_0`**, `int4` KV) | **128K** | **364.0** (360.0) | **406.8** (399.0) | 296.2 (294.4) | **10.70 GiB** (`10,961 MiB`) | 189.2 W | `wave40_qwen4_fast_sub10g_dfq8_128k.json` |
| **Wave 40 (`94e7d84`)** | **`qwen4_fast_iq` + `IQ1_S` fix** (`Sub10G-MTP`, **DFlash2 `Q4_0`**, `int4` KV, strict Sub10G) | **16K** | — | **402.3** (393.6) | — | **9.93 GiB** (`10,165 MiB`) | 190.3 W | `launch.sh qwen4fast-sub10g` |
| **Wave 39** | **`qwen4_fast_iq` + `IQ1_S` fix** (`Sub10G-MTP`, **DFlash2 `Q4_0`**, `int4` KV) | **128K** | **367.4** (363.4) | **401.0** (393.3) | 296.5 (294.7) | **10.58 GiB** (`10,839 MiB`) | 192.2 W | `wave39_qwen4_fast_sub10g_128k.json` |
| **Wave 38 (`9f8fd46`)** | **`qwen4_fast_iq` + `IQ1_S` fix** (`GSQ-RCO-IQ2_S`, **DFlash2 `Q4_0`**, `int4` KV) | **128K** | **281.2** (278.9) | **398.8** (391.3) | 282.5 (280.7) | **12.84 GiB** (`13,151 MiB`) | 196.3 W | `wave38_qwen4_fast_iq2s_128k.json` |
| **Wave 37 (`54998c4`)** | **Centurion `flagship`** (`llama.cpp`, `Sub10G-MTP`, **DFlash2 `Q8_0`**, `hw=1`, `rpb=4`, `reg-hoist`, `HYBRID_COPY=0`) | **128K** | — | **360.88** (287.82) | **341.61** (320.83) | **10.56 GiB** | 172 W | `AGENTIC_EDIT`: **499.73** (`14.25 ms/cyc` `CODE_EDIT_1K`) |
| **Wave 37 (`54998c4`)** | **Centurion `flagship`** (`llama.cpp`, `Sub10G-MTP`, **DFlash2 `Q8_0`**, **`LLAMA_HYBRID_COPY=1`**) | **128K–256K** | — | **357.28** (293.24) | — | **10.56 GiB** | 172 W | **`13.97 ms/cyc`**; `AGENTIC_EDIT`: **555.49** (`12.87 ms/cyc`) |
| **Wave 32 (`8ed1c60`)** | **Centurion `flagship`** (`llama.cpp`, `Sub10G-MTP`, `DFlash2 Q8_0`, `CHUNK_SIZE=0` + `ASYNC_SET_TENSOR=1`) | **256K** | **230.59** (210.00) | **352.22** (301.40) | **350.93** (330.51) | **10.56 GiB** | 172 W | `wave32_37_baremetal_audit.json` (`14.23 ms/cyc`) |
| **Wave 31** | **Centurion `sub10g`** (`llama.cpp`, `Sub10G-MTP`, `DFlash2 Q4_0`, `-ot token_embd=CPU`) | **128K** | 189.0 (174.3) | **330.33** (291.4) | **333.43** (314.5) | **9.87 GiB** (`10,103 MiB`) | 168 W | `wave31_sub10g_300tps.json` (`14.06 ms/cyc`) |
| **Ref (`wave18`)** | **Basalt `v0.7.1`** (`NVFP4.basalt`, `spec=8`, `q4_0` KV, **`+8.0 GiB` RAM** expert spill) | **256K** | 253.90 (243.46) | 348.20 (322.97) | **358.00** (346.40) | ~14.3 GiB (`15,631 MiB` total) | 186.1 W | `wave18_basalt_v071_256k.json` (`205 MiB` VRAM free) |
| **Wave 21B** | **Centurion `quality`** (`llama.cpp`, `GSQ-RCO-IQ2_S`, `DFlash2 Q8_0`) | **256K** | 224.56 (206.33) | 312.22 (278.60) | 328.58 (315.95) | **13.51 GiB** | 172.5 W | `wave21b_ram_warmed.json` (`dl=5.31`) |
| **Wave 19B** | `Sub10G-MTP` + DFlash2 `hc_mix` fix (`Q8_0`) | 256K | 217.34 (197.24) | 315.33 (285.16) | 316.97 (304.62) | 12,665 MiB total | 172.5 W | `wave19b_df2_hcmix.json` |
| **Wave 14** | `Sub10G-MTP` + Native MTP (`-b 512 -ub 256`, `n_max=4`, FlashHead 32) | 256K | 186.36 (170.00) | 270.62 (246.93) | 225.44 (210.07) | 12,606 MiB total | 174.7 W | `wave14_sub10g_270tps.json` |
| **Wave 12** | `GSQ-RCO-IQ2_S` + Native MTP (`n_max=5`, `-bs`, FlashHead 32) | 256K | 183.77 (169.87) | 259.76 (245.20) | — | 15,163 MiB total | 193.9 W | `wave12_sub10g_flashhead.json` |
| **Wave 6** | `L4-Fast-NVFP4` + DFlash2 `Q4_0` (`MMID_MAX=4`) | 256K | 153.08 (142.56) | 201.89 (188.09) | — | ~10.5 GiB | 163.2 W | `wave6_l4_200_and_sub10g.json` (64K NIAH FAIL) |
| **Wave 1C** | `NVFP4-Q2K` (`-ncmoe 0`, no draft) | 128K | 138.67 | 138.39 | — | 14,664 MiB total | 146.2 W | `wave1c_sm120_nvfp4.json` |
| **Ref** | **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.70 (97.54) | 140.30 (105.90) | — | ~13.6 GiB | 175.2 W | Reference |
| **Base** | `llama.cpp Q4_K_M` (`-ncmoe 40 --moe-cache-mib 10240`, no draft) | 128K | 71.01 | 69.48 | — | ~13.9 GiB | 124.7 W | `wave1c` |

---

## 2. Cycle-Time Reconciliation & Kernel Microbenchmarks

### Reconciling `5.31 / 328.6 = 16.16 ms/cycle` vs `14.5 ms` GPU Kernel Time
Early profiling (`wave21b`) showed `328.6 tok/s` at `dl=5.31` (`16.16 ms/cycle`), leaving `1.66 ms/cycle` unaccounted for above raw GPU kernel execution:
1. **Default `GGML_CUDA_GRAPH_CHUNK_SIZE` splitting:** `ggml_cuda` split the target decode graph into `16.5 cudaGraphLaunch` calls/cycle. Setting `GGML_CUDA_GRAPH_CHUNK_SIZE=0` collapsed this to `2` launches/cycle (**`-0.57 ms/cycle`**).
2. **Synchronous H2D `set_tensor` stalls:** `39.5 cudaStreamSynchronize` calls/cycle during input tensor staging (`0.901 ms`). Replacing with a 4 MiB zero-sync pinned H2D ring + `cudaStreamWaitEvent` (`GGML_CUDA_ASYNC_SET_TENSOR=1`) cut `set_inp` to `0.206 ms` (**`-0.83 to -0.90 ms/cycle`**, `+20 tok/s`).
3. **Half-warp `ffn_down_exps` + `y_q8_1` register hoist (`7cdee67`, `54998c4`):** `llama-bench pp8` dropped from `13.76 -> 10.78 ms/pass` (`-2.98 ms`, `+27.6%`) on `Sub10G-MTP` and `14.77 -> 11.19 ms/pass` (`-3.58 ms`, `+32.0%`) on `GSQ-RCO-IQ2_S`. Combined with `LLAMA_HYBRID_COPY=1`, `CODE_EDIT_1K` broke the 14 ms barrier (**`13.97 ms/cycle`**).
4. **Zero-`ggml` Mega-Graph (`qwen4_fast_iq`, Wave 40):** Bypassing `ggml_backend_sched` completely yields `T=1 dense = 6.68 ms`, `T=8 verify = 7.86 ms`, `DFlash2 draft = 1.28 ms`, **`DF+Verify mega-graph = 9.72 ms`**, `commit = 0.47 ms` (**`10.19 ms/cycle` total**).

---

## 3. Determinism, Greedy Parity & Long-Context Verification

All parity checks run at `temp=0` against matching non-speculative (`nospec`) target outputs:

- **Non-deterministic `split_k=4` FP `atomicAdd` fix (`8ed1c60`):** Gated off `mmf.cuh:217` `split_k=4` on `ssm_beta_alpha`. Result:
  - `nospec` (3/3 runs) + `-ot token_embd=CUDA0` host-gather PLE: **4/4 identical MD5 (`f8f55886f6437bc0ae1ebd7169123087`)**.
  - `DFlash2` Run A vs Run B (256 tok, 62 rollbacks, `acc=192/434`): **`exact_text=True`, `max_lp_diff=0.00000000`**.
  - Context-boundary shift (`-c 1024`, `prompt_n=518`, `n_pred=506`, `truncated=1`, `acc=387/784`): **`exact_match=True`**.
  - `async_h2d` vs `sync_h2d`, `hw=1 rpb=4` vs `hw=0 rpb=2`, and `hybrid_b8` vs `base_b8`: **`exact_match=True`** across all tested prompts.
- **`qwen4_fast_iq` `IQ1_S` parity fix (`patches/qwen4_fast_iq1s.patch`):**
  - Unpatched `qwen4_fast_iq` silently dropped all 6 `GGML_TYPE_IQ1_S` (type 19) MoE tensors (`default: break;`), failing `temp=0` determinism (`df1 != df2`) and parity (`0/256`).
  - Patched `qwen4_fast_iq`: **`256/256` exact match (`ns1 == ns2 == df1 == df2 == hybrid`)** on both `rust_1k` (`B<=64`) and `code_edit_1k` (`B=124`), and **`256/256` exact match** on `Sub10G-MTP + DFlash2 Q8_0` (`wave40`).
- **Occupied NIAH (`GSQ-RCO-Sub10G-MTP`, `wave14_verify_sub10g.json`):** `8K` (`SAPPHIRE-7419`), `32K` (`COBALT-8832`), and `64K` (`OBSIDIAN-5194`) all **PASS** (`100%`).
