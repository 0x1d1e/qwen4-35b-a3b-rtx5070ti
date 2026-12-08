<div align="center">

# qwen4-35b-a3b-rtx5070ti

**An empirical systems study in pushing Qwen4-35B-A3B from `69.5` to `406.8 tok/s` (`5.85x`) on a single 16 GB Blackwell GPU—with bit-exact greedy parity and zero host-RAM expert spilling.**

[![Peak Decode](https://img.shields.io/badge/CODE__EDIT__1K-406.8_tok%2Fs-3fb950?style=flat-square)](docs/benchmarks.md)
[![Agentic Edit](https://img.shields.io/badge/AGENTIC__EDIT-555.5_tok%2Fs-f778ba?style=flat-square)](docs/benchmarks.md)
[![Sustained 2K](https://img.shields.io/badge/Sustained_2K-350.9_tok%2Fs-58a6ff?style=flat-square)](docs/benchmarks.md)
[![Strict Sub10G](https://img.shields.io/badge/Sub10G_(%E2%89%A410_GiB)-402.3_tok%2Fs-d2a8ff?style=flat-square)](docs/benchmarks.md)
[![Parity](https://img.shields.io/badge/Greedy_Parity-100%25_0--diff-76b900?style=flat-square)](docs/benchmarks.md)

</div>

---

Serving a 35B-parameter hybrid MoE-GDN-QSA model (`Qwen4-35B-A3B`, 256 experts, 30 Gated DeltaNet layers, 10 QSA attention layers, 248K vocabulary, Per-Layer Embeddings) on a single **16 GB RTX 5070 Ti** (`sm_120a`, 896 GB/s GDDR7) is bottlenecked by three distinct walls: **VRAM capacity**, **speculative draft alignment**, and **host-to-device graph launch latency**.

Standard `llama.cpp` (`Q4_K_M`, 40 experts offloaded) starts at **`69.5 tok/s`**. Competitor engines like Basalt `v0.7.1` reach `348.2 tok/s` (`CODE_EDIT_1K`), but require `~14.3 GiB` VRAM plus **`8.0 GiB` of host-RAM expert spilling**—leaving only `205 MiB` free.

Through targeted kernel, precision, and graph-execution interventions across both `llama.cpp` and a patched zero-`ggml` CUDA mega-graph engine (`qwen4_fast_iq`), we achieve:
- **`406.8 tok/s` decode (`399.0 tok/s` wall)** on `CODE_EDIT_1K` and **`364.0 tok/s`** on `RUST_1K` at **`10.70 GiB` process VRAM** (`0` RAM experts, **`9.72 ms`** `DF+Verify` mega-graph).
- **`402.3 tok/s` decode (`393.6 tok/s` wall)** within a strict **`<= 10.00 GiB`** process VRAM budget (`9.93 GiB`, `16K` ctx) via `qwen4fast-sub10g`, and **`333.4 tok/s`** sustained 2K at **`9.87 GiB`** (`128K` ctx) in `llama.cpp`.
- **`360.9 tok/s`** `CODE_EDIT_1K` (`13.97 ms/cycle`), **`555.5 tok/s`** `AGENTIC_EDIT` (`12.87 ms/cycle`), and **`350.9 tok/s`** `SUSTAINED_2K` at `256K` context in `llama.cpp` (`54998c4`).
- **100% deterministic, bit-exact `0-diff` greedy parity** against non-speculative target decoding.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Qwen4-35B-A3B RTX 5070 Ti Decode Throughput" src="assets/benchmarks-dark.svg" width="920">
  </picture>
</p>

## Empirical Summary

All measurements on RTX 5070 Ti 16GB (`sm_120a`), i7-14700F, 48 GB RAM, WSL2 Linux 6.18 (`temp=0`, committed output tokens only). `Process VRAM` is the live `before`/`after` `nvidia-smi` delta (`1 GiB = 1024 MiB`), with zero hardcoded desktop offsets.

| Configuration | Context | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | `SUSTAINED_2K` (Wall) | Process VRAM | Power | Verification |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen4fast`** (`qwen4_fast_iq` + `IQ1_S` fix, `Sub10G-MTP`, DFlash2 `Q8_0`) | **128K** | **364.0** (360.0) | **406.8** (399.0) | 296.2 (294.4) | **10.70 GiB** | 189 W | **`9.72 ms` DF+Verify mega-graph**; 0 RAM experts; **100% 0-diff parity** |
| **`qwen4fast-sub10g`** (`qwen4_fast_iq` + `IQ1_S` fix, `Sub10G-MTP`, DFlash2 `Q4_0`) | **16K** | — | **402.3** (393.6) | — | **9.93 GiB** | 190 W | Strictly **`<=10.0 GiB`** (`10,165 MiB`); 0 RAM experts; **100% 0-diff parity** |
| **`qwen4_fast` (`IQ2_S`)** (`qwen4_fast_iq` + `IQ1_S` fix, `GSQ-RCO-IQ2_S`, DFlash2 `Q4_0`) | **128K** | **281.2** (278.9) | **398.8** (391.3) | 282.5 (280.7) | **12.84 GiB** | 196 W | `10.19 ms` DF+Verify; **100% 0-diff parity** (`patches/qwen4_fast_iq1s.patch`) |
| **Centurion `flagship`** (`llama.cpp` `54998c4`, `Sub10G-MTP`, DFlash2 `Q8_0`, `HYBRID_COPY=1`) | **256K** | **230.6** (210.0) | **357.3–360.9** (293.2) | **341.6–350.9** (330.5) | **10.56 GiB** | 172 W | **`13.97 ms/cyc`**, **`AGENTIC_EDIT`: `555.5`** (`12.87 ms/cyc`); 0 RAM experts |
| **Basalt `v0.7.1`** (`NVFP4.basalt`, `spec=8`, `q4_0` KV, **`+8.0 GiB` RAM**) | **256K** | 253.9 (243.5) | 348.2 (323.0) | **358.0** (346.4) | ~14.3 GiB | 186 W | Reference competitor (`205 MiB` VRAM free) |
| **Centurion `sub10g`** (`llama.cpp`, `Sub10G-MTP`, DFlash2 `Q4_0`, `token_embd=CPU`) | **128K** | 189.0 (174.3) | **330.3** (291.4) | **333.4** (314.5) | **9.87 GiB** | 168 W | Strictly **`<=10.0 GiB`** (`10,103 MiB`), 64K NIAH PASS |
| **Centurion `quality`** (`llama.cpp`, `GSQ-RCO-IQ2_S`, DFlash2 `Q8_0`) | **256K** | 224.6 (206.3) | 312.2 (278.6) | 328.6 (316.0) | **13.51 GiB** | 173 W | **`dl=5.31`**; BF16-calibrated GSQ-RCO |
| **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.7 (97.5) | 140.3 (105.9) | — | ~13.6 GiB | 175 W | Reference competitor |
| **llama.cpp `Q4_K_M`** (`-ncmoe 40`, no draft) | 128K | 71.0 | 69.5 | — | ~13.9 GiB | 125 W | Baseline |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/progression-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/progression-light.svg">
    <img alt="Engineering Progression 69.5 to 406.8 tok/s" src="assets/progression-dark.svg" width="920">
  </picture>
</p>

---

## Mechanistic Findings: Where the Speed Actually Came From

### 1. Draft-Target Representation Alignment (`hc_mix` Fix, `+36%`)
Upstream `llama.cpp` (`qwen4exp.cpp`) fed `hc_stream_mean(res_hc)` as the hidden-state tap into RadixArk's DFlash2 drafter, whereas DFlash2 was trained on `attn_mix.cur`—the post-hyper-connection read mixture. Fixing this single tensor tap raised average draft length `dl` from `3.06` to **`4.80–5.31`** (exceeding Basalt's `4.30`), jumping `SUSTAINED_2K` from `225.4` to `317.0 tok/s`.

### 2. Reconciling Host Overhead (`CHUNK_SIZE=0` + 4 MiB Async H2D Ring, `-1.4 ms/cycle`)
Dividing `dl=5.31` by `328.6 tok/s` yields **`16.16 ms/cycle`**, exposing `~1.7 ms/cycle` of host overhead hidden above GPU kernel time:
- **`GGML_CUDA_GRAPH_CHUNK_SIZE=0` (`-0.57 ms/cycle`):** Collapses `16.5` `cudaGraphLaunch` calls/cycle down to `2`.
- **`GGML_CUDA_ASYNC_SET_TENSOR=1` (`-0.83 to -0.90 ms/cycle`, `+20 tok/s`):** A 4 MiB pinned host-to-device ring buffer + `cudaStreamWaitEvent` eliminates `39.5` blocking `cudaStreamSynchronize` calls/cycle (`set_inp` drops `0.901 -> 0.206 ms`).
- **Fixing `mmf.cuh` Non-Determinism:** `split_k=4` FP `atomicAdd` on `ssm_beta_alpha` caused silent `temp=0` divergence across identical runs. Gating it off restored **100% bit-exact parity** (`0.00000000` max logprob diff across 62 rollbacks and context truncation boundaries).

### 3. SM 12.0 Sub-Warp Geometry & Register Hoisting (`mmvq.cu`, `-3.0 ms` `pp8`, `13.97 ms/cyc`)
Profiling `batch=8` target verification in `mmvq.cu` revealed two wasted-bandwidth pathologies:
- **Half-warp `ffn_down_exps` (`7cdee67`):** Because Qwen4's MoE intermediate width is `K=512`, full 32-lane warps left 50% of lanes idle on `IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`. A 16-lane half-warp kernel (`mul_mat_vec_q_moe_halfwarp`) with per-quant `rows_per_block` (`rpb=4` for `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, `rpb=2` for `IQ2_S`) cut `llama-bench pp8` from `13.76 -> 10.78 ms` (`-27.6%`) on `Sub10G-MTP` and `14.77 -> 11.19 ms` (`-32.0%`) on `GSQ-RCO-IQ2_S`.
- **Register-hoisted `y_q8_1` (`54998c4`):** Hoisting `block_q8_1` loads once across `gate+up` `rpb=4` (`vec_dot_iq*_q8_1_reg`) eliminated 8x redundant `y` loads and `IQ1_M` `sumy` `dp4a` recomputation, pushing `CODE_EDIT_1K` to **`360.88 tok/s`** (`14.25 ms/cyc`, beating Basalt `348.2`). Enabling `LLAMA_HYBRID_COPY=1` (strict `b=8`, skipping DFlash2 on 5-gram hits) broke the 14 ms barrier (**`13.97 ms/cyc`**) and drove `AGENTIC_EDIT` to **`555.49 tok/s` (`12.87 ms/cyc`)**.

### 4. Zero-`ggml` Mega-Graph & the Missing `IQ1_S` Kernel (`qwen4_fast_iq`, `9.72 ms/cycle`)
Benchmarking [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast) against our `GSQ-RCO-IQ2_S` and `Sub10G-MTP` weights uncovered why a custom CUDA mega-graph hits **`9.72 ms`** (`DF+Verify`)—and why upstream failed parity on mixed-precision GGUFs:
- **Silent `GGML_TYPE_IQ1_S` (Type 19) Drop:** `DISPATCH_GGML_TYPE` in `kernels_iq_sm86.cuh` omitted `GGML_TYPE_IQ1_S`, causing all 6 `IQ1_S` MoE tensors (`blk.{1,4,5}.ffn_{gate,up}_exps`) to hit `default: break;` and leave `d_moe_inter_q8` uninitialized. Adding `block_iq1_s` + `dot256_sub8_iq1_s` + `dequant256_warp32_to_half` (`patches/qwen4_fast_iq1s.patch`) restored **100% `0-diff` parity (`256/256`)** at **`398.8` / `391.3` wall** (`IQ2_S`).
- **Sub10G-MTP + `DFlash2 Q8_0` (`wave40`):** Packing `Sub10G-MTP` with `BF16` `token_embd` in 0-VRAM UVA pinned RAM plus our `DFlash2 Q8_0` weights hit **`406.8 tok/s` decode (`399.0` wall)** on `CODE_EDIT_1K` and **`364.0 tok/s`** on `RUST_1K` at `10.70 GiB` VRAM—and **`402.3 tok/s` (`393.6` wall)** at **`9.93 GiB` (`<=10.0 GiB` strict)** with `16K` `int4` KV.

### 5. Strictly-Downward Precision Allocation (`GSQ-RCO-Sub10G-MTP`)
Double-quantizing an already quantized model (`Q4_K_M -> L4-Fast`) destroyed 64K needle recall. Starting instead from BF16-calibrated `GSQ-RCO-IQ2_S`, preserving all dense/GDN/QSA/HC tensors, `blk.40` Native MTP (`Q4_K`), and 32 already-compact MoE tensors while quantizing only oversized `IQ3_S`/`IQ2_S` experts downward cut GPU weights from **`12.46 -> 9.34 GiB` (`-3.12 GiB`)** while retaining **100% 64K NIAH pass**.

---

## Negative Results & Falsified Hypotheses

Every intervention below was implemented, benchmarked, and reverted when empirical measurement showed a regression or parity failure:

| Hypothesis / Experiment | Measured Outcome | Root Cause |
|---|---|---|
| **`#4b` `b=12` 2-slot graph + `LLAMA_SUFFIX_EXTEND=1`** | `-140.8 tok/s` (`56.23 ms/cyc`), parity fail | `b=12 > MMVQ_MAX_BATCH_SIZE (8)` drops `IQ1_M` into `F16+cuBLAS` + `35` graph reallocs |
| **`Q8_0` multi-col `MMVQ` fusion (`fusion.cu`)** | `+6.95 ms` `pp8` regression (`10.88 -> 17.83 ms`) | Register spill at `ncols_dst=8` |
| **2-stream `MoE \|\| shexp` (`CONCURRENT_FFN=1`)** | Parity fail + net-flat | `ggml_cuda_pool` scratch aliasing across streams |
| **`mmvf.cu` thin F32/BF16 override** | `-0.6 to -2.1 ms/cyc` | Hurts inside captured CUDA graphs |
| **`ecospec` variable draft buckets (`k=1,3,7`)** | `-114.9 tok/s` (`237.4` vs `352.2`) | Graph bucket thrashing outweighs saved draft compute |
| **`d2t40k` DFlash2 draft** | `-0.79 dl` | Lower draft acceptance than `Q8_0`/`Q4_0` |
| **`NVFP4` dense + `blk.40` MTP `q2_K`** | `-29 to -34 tok/s` | `MMVQ_MAX_NVFP4=0` penalized `b=1` MTP; `q2_K` dropped acc `82.5% -> 73.8%` |

---

## Quick Start

### 1. Build `llama.cpp` for `sm_120a` (12-core cap)

```bash
./scripts/build.sh
```

### 2. Setup Patched `qwen4_fast_iq` (Optional, for `406.8 tok/s` Mega-Graph)

```bash
./scripts/setup_qwen4_fast.sh
```

### 3. Launch Presets (`http://127.0.0.1:8080/v1`)

```bash
./scripts/launch.sh qwen4fast        # 10.70 GiB proc VRAM, 406.8 CODE_EDIT_1K / 399.0 wall / 364.0 RUST_1K (128K ctx, 0-diff)
./scripts/launch.sh qwen4fast-sub10g # 9.93 GiB proc VRAM (<=10.0 GiB strict), 402.3 CODE_EDIT_1K / 393.6 wall (16K ctx, 0-diff)
./scripts/launch.sh flagship         # 10.56 GiB proc VRAM, llama.cpp 357.3-360.9 CODE_EDIT_1K / 555.5 AGENTIC_EDIT (256K ctx)
./scripts/launch.sh sub10g           # 9.87 GiB proc VRAM (<=10.0 GiB strict), llama.cpp 330.3 CODE_EDIT_1K / 333.4 2K (128K ctx)
./scripts/launch.sh quality          # 13.51 GiB proc VRAM, llama.cpp official GSQ-RCO-IQ2_S (312.2 CODE_EDIT_1K / 328.6 2K)
```

---

## Provenance & Ledger

- **Hardware:** RTX 5070 Ti 16GB (`sm_120a`, driver `615.78.05`, CUDA UMD `13.4`, toolkit `12.9`), i7-14700F, 48 GB RAM, WSL2 Linux 6.18.
- **Upstream:** [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) (`80938ab3a9fdf137765dce69ec744ec3f9f77aa5`, untouched) · [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (patched via [`patches/qwen4_fast_iq1s.patch`](patches/qwen4_fast_iq1s.patch)).
- **Docs:** [`docs/benchmarks.md`](docs/benchmarks.md) (full Wave `1C`–`40` ledger & parity receipts) · [`docs/centurion-rtx5070ti-roadmap.md`](docs/centurion-rtx5070ti-roadmap.md) (milestones & frontier).
