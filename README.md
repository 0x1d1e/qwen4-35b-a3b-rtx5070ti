<div align="center">

# qwen4-35b-a3b-rtx5070ti

**Single-machine Qwen4-35B-A3B inference stack tuned exclusively for RTX 5070 Ti 16GB (Blackwell SM 12.0).**

[![Peak Decode](https://img.shields.io/badge/CODE__EDIT__1K-352.2_tok%2Fs-58a6ff?style=flat-square)](docs/benchmarks.md)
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
| **Basalt `v0.7.1`** (`NVFP4.basalt`, `spec=8`, `q4_0` KV, `+8.0 GiB` RAM) | **256K** | **253.9** (243.5) | **348.2** (323.0) | ~14.3 GiB | 186 W | **Sustained 2K: `358.0`** (`346.4` wall); only `205 MiB` VRAM free |
| **Centurion `flagship`** (`Sub10G-MTP`, **DFlash2 `Q8_0`**, `chunk=0` + async H2D) | **256K** | **230.6** (210.0) | **344.7–352.2** (301.4) | **10.56 GiB** | **172 W** | **Sustained 2K: `347.4–350.9`** (`330.5` wall, `14.23 ms/cyc`); **0 RAM experts** |
| **Centurion `quality`** (`GSQ-RCO-IQ2_S`, **DFlash2 `Q8_0`**, `chunk=0` + async H2D) | **256K** | **224.6** (206.3) | **312.2** (278.6) | **13.51 GiB** | 173 W | **Sustained 2K: `328.6`** (`316.0` wall, **`dl=5.31`**); BF16-calibrated GSQ-RCO |
| **Centurion `L4-Fast-NVFP4` + DFlash2(`Q4_0`)** | **256K** | 153.1 (142.6) | 201.9 (188.1) | ~10.5 GiB | 163 W | `9/10`, PPL `1.476`; 8K/32K PASS, 64K FAIL (double-quant) |
| **Centurion `sub10g`** (`Sub10G-MTP`, **DFlash2 `Q4_0`**, `-ot token_embd=CPU`) | **128K** | 189.0 (174.3) | **330.3** (291.4) | **9.87 GiB** | 168 W | Strictly `<=10.0 GiB` (`10,103 MiB`), **Sustained 2K: `333.4`** (`314.5` wall), **0 RAM experts** |
| **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.7 (97.5) | 140.3 (105.9) | ~13.6 GiB | 175 W | Reference competitor |
| **llama.cpp `Q4_K_M`** (`-ncmoe 40`, no draft) | 128K | 71.0 | 69.5 | ~13.9 GiB | 125 W | Baseline |

> **Other engines tested on this host:** Kinetic `0.1.1` (`--features cuda`) fails on split Q4_K_M (`missing per_layer_token_embd.weight`) and timed out (>60s) on single-file `NVFP4-Q2K`. Basalt `v0.7.1` was benchmarked live via our `uv` CUDA 13 shim (`/tmp/cu13`, `wave18_basalt_v071_256k.json`). Basalt leads peak raw throughput (`348.2` vs `323.2` `CODE_EDIT_1K`, `358.0` vs `328.6` sustained 2K) via fused SM 12.0 NVFP4 MoE + `spec=8` (`dl=4.3`), while Centurion uses **`3.8–4.4 GiB` less VRAM** (`~10.3` / `~9.9 GiB` vs `~14.3 GiB` + `8.0 GiB` RAM) and zero host-RAM expert spilling.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/progression-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/progression-light.svg">
    <img alt="Engineering Progression 69.5 to 270.6 tok/s" src="assets/progression-dark.svg" width="920">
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

**Flagship (`344.7–352.2 CODE_EDIT_1K`, `347.4–350.9` sustained 2K, 256K ctx, `10.56 GiB` process VRAM):**

```bash
LLAMA_KV_RESIDENT=8192 GGML_CUDA_SM120_MMID_MAX=-1 \
GGML_CUDA_GRAPH_FAST_REPLAY=1 GGML_CUDA_GRAPH_CHUNK_SIZE=0 GGML_CUDA_ASYNC_SET_TENSOR=1 \
./engines/llama.cpp/build-sm120/bin/llama-server \
  -m models/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf \
  -c 262144 -ngl 99 -ncmoe 0 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  -t 8 -tb 12 -b 128 -ub 64 -np 1 -bs -ot "token_embd=CUDA0" \
  --spec-type draft-dflash2 -md models/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf -ngld 99 --spec-draft-n-max 7
```

Or use the built-in launcher presets:

```bash
./scripts/launch.sh flagship   # 10.56 GiB proc VRAM, 344.7-352.2 CODE_EDIT_1K / 347.4-350.9 2K (256K ctx)
./scripts/launch.sh sub10g     # ~9.9 GiB process VRAM (<10 GB strict), 226.2 CODE_EDIT_1K
./scripts/launch.sh quality    # ~13.6 GiB process VRAM, official GSQ-RCO-IQ2_S (259.8 CODE_EDIT_1K)
```

## What Actually Worked

1. **`qwen4exp.cpp` DFlash2 `hc_mix` fix (`+73 tok/s`, `+36%`):** Fixed upstream `llama.cpp` feeding `hc_stream_mean(res_hc)` instead of `attn_mix.cur` (the hyper-connection read's mixed rows that RadixArk DFlash2 was trained on). Jumped DFlash2 `dl` from `3.06 -> 4.80–5.04` (higher `dl` than Basalt's `4.30`!) and pushed sustained 2K from `225.4 -> 317.0 tok/s` (`304.6` wall).
2. **Strictly-downward `GSQ-RCO-Sub10G-MTP`:** Starts from BF16-calibrated `GSQ-RCO-IQ2_S`, copies 32 already-compact MoE tensors + all dense/GDN/QSA/HC + `blk.40` Native MTP (`Q4_K`) untouched, and quantizes only oversized `IQ3_S`/`IQ2_S` experts downward with Unsloth imatrix + `token_embd -> Q4_K` (CPU) + `output.weight -> Q4_0`. Cuts GPU weights from **12.46 -> 9.34 GiB (-3.12 GiB)** while keeping 64K NIAH at 100% pass.
2. **SM 12.0 `MMID_MAX=0` (`ggml-cuda/mmvq.cu`):** Routes `IQ1_M`/`IQ2_*` MoE `MUL_MAT_ID` to Blackwell `mmq-few` tensor cores (`+17%` to `+26%`).
3. **Target backend sampling (`-bs`):** Drops 5–6 MB/step FP32 logit D2H copies and 248K-vocab CPU argmax (`+10 tok/s`).
4. **FlashHead MTP sidecar (`4.95 MiB`, `PROBES=32`):** Probes 32/1024 LM-head clusters during the 4 sequential MTP draft steps (`32x` less LM-head bandwidth, zero target verification loss, `+13` to `+20 tok/s`).

<details>
<summary><strong>Rejected Experiments (Reverted on Measurement)</strong></summary>

| Experiment | Measured Impact | Why |
|---|---:|---|
| `mmvf.cu` small-row F32/BF16 override (`5b2b758`) | `-4.1 tok/s` | Hurts inside CUDA graphs (`178.2 -> 174.1`) |
| `NVFP4` dense + `blk.40` MTP `q2_K` (`v2`) | `-29 to -34 tok/s` | `MMVQ_MAX_NVFP4=0` penalized batch=1 MTP steps; `q2_K` dropped MTP acc `82.5% -> 73.8%` |
| Shape-aware `NVFP4` `<=512` rows -> `MMVQ` | `-18.4 tok/s` | Blackwell FP4 `MMQ` beats `MMVQ` on 512-row shared experts at `ne11=8` |
| `Q4_K_M -> L4-Fast` double-quantization | `64K NIAH FAIL` | Double-quantized early layers lost long-range needle recall; fixed by `GSQ-RCO-Sub10G-MTP` |
| `ngram-simple,draft-mtp` chaining | `-18.4 tok/s` | Broke CUDA graph uniformity (`246.9 -> 228.4`) |

</details>

<details>
<summary><strong>Hardware & Provenance</strong></summary>

- **Machine:** NVIDIA GeForce RTX 5070 Ti 16GB (`sm_120a`, driver `615.78.05`, CUDA UMD `13.4`, toolkit `12.9`), Intel Core i7-14700F (28 threads), 48 GB RAM, WSL2 Linux 6.18.
- **Upstream Research:** Built on [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) synced through commit `80938ab3a9fdf137765dce69ec744ec3f9f77aa5` (preserved untouched).
- **Docs:** [`docs/benchmarks.md`](docs/benchmarks.md) (full wave ledger & raw JSON index) · [`docs/centurion-rtx5070ti-roadmap.md`](docs/centurion-rtx5070ti-roadmap.md) (roadmap to 300+ TPS).

</details>
