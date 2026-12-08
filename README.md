<div align="center">

# qwen4-35b-a3b-rtx5070ti

**Single-machine Qwen4-35B-A3B inference stack tuned exclusively for RTX 5070 Ti 16GB (Blackwell SM 12.0).**

[![Peak Decode](https://img.shields.io/badge/CODE__EDIT__1K-406.8_tok%2Fs-58a6ff?style=flat-square)](docs/benchmarks.md)
[![Agentic Edit](https://img.shields.io/badge/AGENTIC__EDIT-555.5_tok%2Fs-f778ba?style=flat-square)](docs/benchmarks.md)
[![Sustained 2K](https://img.shields.io/badge/Sustained_2K-350.9_tok%2Fs-3fb950?style=flat-square)](docs/benchmarks.md)
[![Context](https://img.shields.io/badge/Context-256K_(64K_NIAH_PASS)-d2a8ff?style=flat-square)](docs/benchmarks.md)
[![Target](https://img.shields.io/badge/Target-RTX_5070_Ti_sm__120a-76b900?style=flat-square)](#hardware--provenance)

</div>

No portability layers, no multi-GPU abstractions, no projections. Every number below is measured on one RTX 5070 Ti 16GB (`temp=0`, committed output tokens only).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Qwen4-35B-A3B RTX 5070 Ti Decode Throughput" src="assets/benchmarks-dark.svg" width="920">
  </picture>
</p>

## Benchmarks

All runs on RTX 5070 Ti 16GB (896 GB/s GDDR7, 70 SMs, `sm_120a`), i7-14700F, 48 GB RAM, WSL2 Linux 6.18. `Process VRAM` is measured via live `before`/`after` `nvidia-smi` delta in `MiB`/`GiB` (`1 GiB = 1024 MiB`, zero hardcoded desktop offset).

| Configuration | Context | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | Process VRAM | Power | Verification |
|---|---:|---:|---:|---:|---:|---|
| **Centurion `flagship`** (`Sub10G-MTP`, **DFlash2 `Q8_0`**, half-warp `ffn_down` + reg-hoist `y_q8_1` + `HYBRID_COPY=1`) | **128K–256K** | **230.6** (210.0) | **357.3–360.9** (293.2) | **10.56 GiB** | **172 W** | **`13.97 ms/cyc`**, **`AGENTIC_EDIT`: `555.5`** (`12.87 ms/cyc`), **Sustained 2K: `341.6–350.9`** (`330.5` wall); **0 RAM experts**, **100% deterministic parity** |
| **Basalt `v0.7.1`** (`NVFP4.basalt`, `spec=8`, `q4_0` KV, `+8.0 GiB` RAM) | **256K** | **253.9** (243.5) | **348.2** (323.0) | ~14.3 GiB | 186 W | **Sustained 2K: `358.0`** (`346.4` wall); only `205 MiB` VRAM free |
| **qwen4_fast + `IQ1_S` fix** (`Sub10G-MTP` + `DFlash2 Q8_0`, `INT4` KV) | **128K** | **364.0** (360.0) | **406.8** (399.0) | **10.70 GiB** | **189 W** | **`DF+Verify`: `9.72 ms`** (`T=8: 7.86 ms`), **Sustained 2K: `296.2`** (`294.4` wall); **0 RAM experts**, **100% 0-diff parity** |
| **qwen4_fast + `IQ1_S` fix** (`qwen4_fast_iq`, `GSQ-RCO-IQ2_S` + `DFlash2 Q4_0`, `INT4` KV) | **128K** | **281.2** (278.9) | **398.8** (391.3) | **12.84 GiB** | 196 W | **`DF+Verify`: `10.19 ms`** (`T=8: 8.06 ms`), **Sustained 2K: `282.5`** (`280.7` wall); **100% 0-diff parity** (`256/256`, `patches/qwen4_fast_iq1s.patch`) |
| **Centurion `sub10g`** (`Sub10G-MTP`, **DFlash2 `Q4_0`**, `-ot token_embd=CPU`) | **128K** | 189.0 (174.3) | **330.3** (291.4) | **9.87 GiB** | 168 W | Strictly `<=10.0 GiB` (`10,103 MiB`), **Sustained 2K: `333.4`** (`314.5` wall), **0 RAM experts** |
| **Centurion `quality`** (`GSQ-RCO-IQ2_S`, **DFlash2 `Q8_0`**, `chunk=0` + async H2D) | **256K** | **224.6** (206.3) | **312.2** (278.6) | **13.51 GiB** | 173 W | **Sustained 2K: `328.6`** (`316.0` wall, **`dl=5.31`**); BF16-calibrated GSQ-RCO |
| **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.7 (97.5) | 140.3 (105.9) | ~13.6 GiB | 175 W | Reference competitor |
| **llama.cpp `Q4_K_M`** (`-ncmoe 40`, no draft) | 128K | 71.0 | 69.5 | ~13.9 GiB | 125 W | Baseline |

> **Head-to-head engine notes:** Centurion `flagship` (`54998c4`) now beats Basalt `v0.7.1` on `CODE_EDIT_1K` (**`360.9`** vs `348.2`, `+12.7 tok/s`) while using **`~3.7 GiB` less VRAM** (`10.56 GiB` vs `~14.3 GiB` + `8.0 GiB` RAM) and zero host-RAM expert spilling. [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast) (`qwen4_fast_iq`, `wave38_qwen4_fast_iq2s_128k.json`) proves a custom zero-`ggml` mega-graph hits **`10.19 ms/cyc`** (**`398.8` decode / `391.3` wall** `CODE_EDIT_1K`, **`281.2`** `RUST_1K` on `GSQ-RCO-IQ2_S`) with **100% 0-diff parity** once missing `GGML_TYPE_IQ1_S` (type `19`, 6 MoE tensors in `blk.{1,4,5}`) is patched (`patches/qwen4_fast_iq1s.patch`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/progression-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/progression-light.svg">
    <img alt="Engineering Progression 69.5 to 360.9 tok/s" src="assets/progression-dark.svg" width="920">
  </picture>
</p>

## Quick Start

### 1. Build for `sm_120a`

```bash
./scripts/build.sh
```

### 2. Build `GSQ-RCO-Sub10G-MTP` + FlashHead Sidecar

```bash
# Requires official GSQ-RCO-IQ2_S + Unsloth imatrix in models/
./scripts/build_gsq_sub10g_mtp.sh
python3 scripts/build_flashhead.py \
  --input models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --output models/FlashHead/gsq-rco-c1024-m243.fh.gguf
```

### 3. Run

**Flagship (`357.3–360.9 CODE_EDIT_1K`, `555.5 AGENTIC_EDIT`, `341.6–350.9` sustained 2K, `10.56 GiB` process VRAM):**

```bash
LLAMA_KV_RESIDENT=8192 LLAMA_HYBRID_COPY=1 GGML_CUDA_SM120_MMID_MAX=-1 \
GGML_CUDA_GRAPH_FAST_REPLAY=1 GGML_CUDA_GRAPH_CHUNK_SIZE=0 GGML_CUDA_ASYNC_SET_TENSOR=1 \
./engines/llama.cpp/build-sm120/bin/llama-server \
  -m models/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf \
  -c 262144 -ngl 99 -ncmoe 0 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  -t 8 -tb 12 -b 128 -ub 64 -np 1 -bs -ot "token_embd=CUDA0" \
  --spec-type draft-dflash2 -md models/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf -ngld 99 --spec-draft-n-max 7
```

Or use the built-in launcher presets:

```bash
./scripts/launch.sh qwen4fast        # 10.70 GiB proc VRAM, 406.8 CODE_EDIT_1K / 399.0 wall / 364.0 RUST_1K (128K ctx, 0-diff)
./scripts/launch.sh qwen4fast-sub10g # 9.93 GiB proc VRAM (<=10.0 GiB strict), 402.3 CODE_EDIT_1K / 393.6 wall (16K ctx, 0-diff)
./scripts/launch.sh flagship         # 10.56 GiB proc VRAM, llama.cpp 357.3-360.9 CODE_EDIT_1K / 555.5 AGENTIC_EDIT (256K ctx)
./scripts/launch.sh sub10g           # 9.87 GiB proc VRAM (<=10.0 GiB strict), llama.cpp 330.3 CODE_EDIT_1K / 333.4 2K (128K ctx)
./scripts/launch.sh quality          # 13.51 GiB proc VRAM, llama.cpp official GSQ-RCO-IQ2_S (312.2 CODE_EDIT_1K / 328.6 2K)
```

## What Actually Worked

1. **`qwen4exp.cpp` DFlash2 `hc_mix` fix (`+73 tok/s`, `+36%`):** Fixed upstream `llama.cpp` feeding `hc_stream_mean(res_hc)` instead of `attn_mix.cur` (the hyper-connection read's mixed rows that RadixArk DFlash2 was trained on). Jumped DFlash2 `dl` from `3.06 -> 4.80–5.31` (higher `dl` than Basalt's `4.30`!).
2. **Custom `mmvq.cu` half-warp `ffn_down_exps` + per-quant `rpb` + reg-hoisted `y_q8_1` (`7cdee67`, `54998c4`):** Eliminated 50% dead warp lanes on `ncols_x=512` `IQ1_M`/`IQ2_*` (`pp8` `13.76 -> 10.78 ms`, `-2.98 ms` on `Sub10G-MTP`; `14.77 -> 11.19 ms`, `-3.58 ms` on `IQ2_S`) and hoisted `block_q8_1` into registers once across `gate+up` `rpb=4`, pushing `CODE_EDIT_1K` to **`360.9 tok/s`**.
3. **Single-graph (`CHUNK_SIZE=0`) + 4 MiB async H2D ring (`8ed1c60`) + `LLAMA_HYBRID_COPY=1` (`54998c4`):** Collapsed `16.5 -> 2` `cudaGraphLaunch`/cyc and `39.5 -> 0` `cudaStreamSynchronize`/cyc (`-1.4 ms/cyc`, `+20 tok/s`), gated off non-deterministic `mmf.cuh` `split_k=4` `atomicAdd` for 100% greedy parity, and enabled strict-`b=8` 5-gram hybrid copy (**`13.97 ms/cyc`** `CODE_EDIT_1K`, **`555.5 tok/s`** `AGENTIC_EDIT`).
4. **Strictly-downward `GSQ-RCO-Sub10G-MTP`:** Starts from BF16-calibrated `GSQ-RCO-IQ2_S`, keeps 32 compact MoE tensors + all dense/GDN/QSA/HC + `blk.40` Native MTP (`Q4_K`) untouched, and quantizes only oversized `IQ3_S`/`IQ2_S` experts downward. Cuts GPU weights **12.46 -> 9.34 GiB (-3.12 GiB)** with 64K NIAH 100% pass.
5. **Target backend sampling (`-bs`) & FlashHead MTP sidecar:** Eliminates per-step 5–6 MB FP32 logit D2H copies (`+10 tok/s`).

<details>
<summary><strong>Rejected Experiments (Reverted on Measurement)</strong></summary>

| Experiment | Measured Impact | Why |
|---|---:|---|
| `#4b` `b=12` 2-slot graph + `LLAMA_SUFFIX_EXTEND=1` | `-140.8 tok/s` (`56.2 ms/cyc`) | `b=12 > MMVQ_MAX_BATCH_SIZE (8)` drops `IQ1_M` into `F16+cuBLAS`, `35` graph reallocs, parity fail |
| `Q8_0` multi-col `MMVQ` fusion (`fusion.cu`) | `-6.95 ms` `pp8` | Register spill at `ncols_dst=8` (`10.88 -> 17.83 ms`) |
| 2-stream `MoE \|\| shexp` (`CONCURRENT_FFN=1`) | Parity fail + net-flat | `ggml_cuda_pool` scratch aliasing across streams |
| `mmvf.cu` thin F32/BF16 override | `-0.6 to -2.1 ms/cyc` | Hurts inside CUDA graphs |
| `NVFP4` dense + `blk.40` MTP `q2_K` (`v2`) | `-29 to -34 tok/s` | `MMVQ_MAX_NVFP4=0` penalized batch=1 MTP; `q2_K` dropped acc `82.5% -> 73.8%` |
| `ecospec` variable buckets (`k=1,3,7`) | `-114.9 tok/s` | Graph bucket thrashing (`237.4` vs `352.2`) |
| `d2t40k` DFlash2 draft | `-0.79 dl` | Lower draft acceptance than `Q8_0`/`Q4_0` |

</details>

<details>
<summary><strong>Hardware & Provenance</strong></summary>

- **Machine:** NVIDIA GeForce RTX 5070 Ti 16GB (`sm_120a`, driver `615.78.05`, CUDA UMD `13.4`, toolkit `12.9`), Intel Core i7-14700F (28 threads, builds capped at `-j12`), 48 GB RAM, WSL2 Linux 6.18.
- **Upstream Research:** Built on [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) synced through commit `80938ab3a9fdf137765dce69ec744ec3f9f77aa5` (preserved untouched).
- **Docs:** [`docs/benchmarks.md`](docs/benchmarks.md) (full wave ledger & raw JSON index) · [`docs/centurion-rtx5070ti-roadmap.md`](docs/centurion-rtx5070ti-roadmap.md) (roadmap to 300+ TPS).

</details>
