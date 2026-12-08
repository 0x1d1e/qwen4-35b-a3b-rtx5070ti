# qwen4-35b-a3b-rtx5070ti (Project Centurion — Blackwell SM 12.0)

Dedicated **Qwen4-35B-A3B** inference runtime, quantization pipeline, and benchmark suite optimized exclusively for **NVIDIA GeForce RTX 5070 Ti 16GB (Blackwell, `sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2)** on Intel Core i7-14700F (28 logical CPUs) / 48 GB RAM / WSL2 Linux 6.18.

- **Upstream RTX 3050 Provenance:** [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) synced through commit `03ab48427685ac391b4763b14a383a5beaad79d1` (original repo untouched).

## Measured Benchmarks (RTX 5070 Ti 16GB, `temp=0`, 1,024-tok committed output)

> `nvidia-smi` total includes ~1,266 MiB WSL2 desktop baseline; process VRAM = total − ~1,266 MiB.

| Engine / Preset | Context | `RUST_1K` Decode (Wall) | `CODE_EDIT_1K` Decode (Wall) | `nvidia-smi` Total (Process) | Power | Quality / NIAH |
|---|---:|---:|---:|---:|---:|---|
| **Centurion `GSQ-RCO-Sub10G-MTP` + FlashHead(32) + MTP(`n=4`) + `-bs`** | **256K** | **208.91** (188.46) | **270.62** (246.93) | 12,606 MiB (~11.0 GiB) | 175 W | 4/4 core PASS (`284.5` math); **8K/32K/64K NIAH PASS** (`121.98 tok/s` @ 64K); **Sustained 2K: `225.44` (`210.07` wall)** |
| **Centurion `GSQ-RCO-IQ2_S` + FlashHead(32) + MTP(`n=5`) + `-bs`** | **256K** | 183.77 (169.87) | **259.76** (245.20) | 15,163 MiB (~13.6 GiB) | 194 W | Official BF16-calibrated GSQ-RCO (`9/10`, `PPL 2.153`) |
| **Centurion `GSQ-RCO-IQ2_S` + MTP(`n=4`) + `-bs` (no FH)** | **256K** | **204.49** (186.55) | 235.04 (224.34) | 14,785 MiB (~13.2 GiB) | 182 W | Official BF16-calibrated GSQ-RCO |
| **Centurion `GSQ-RCO-Sub10G-MTP` Strict `<10 GB` (`-ncmoe 8`, FH32, MTP `n=4`)** | **256K** | 132.91 (123.23) | **168.11** (155.89) | **11,471 MiB (~9.9 GiB)** | 138 W | Strict `<10 GB` process VRAM, 256K capacity |
| **Centurion `L4-Fast-NVFP4` + DF2 `Q4_0` + `MMID_MAX=4`** | **256K** | 153.08 (142.56) | 201.89 (188.09) | 12,051 MiB (~10.5 GiB) | 163 W | `9/10`, `PPL 1.476`; 8K/32K PASS, 64K FAIL (double-quant) |
| **Centurion `NVFP4-Q2K` + DF2 `Q4_0`** | 128K | 158.22 (148.50) | 198.82 (190.94) | 15,133 MiB (~13.6 GiB) | 161 W | Self-contained unit-scale SM 12.0 NVFP4 |
| **Strata `0.1.75.1`** (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.70 (97.54) | 140.30 (105.90) | 15,184 MiB (~13.6 GiB) | 175 W | Reference competitor |
| **Centurion `Q4_K_M` baseline** (no draft, `-ncmoe 40`) | 128K | 71.01 | 69.48 | 15,509 MiB (~13.9 GiB) | 125 W | Baseline llama.cpp |
| **Kinetic `0.1.1` (`cuda`)** | — | — | — | — | — | Fails on split Q4_K_M (`missing per_layer_token_embd.weight`); >60s timeout on single-file NVFP4-Q2K |
| **Basalt `v0.7.1` (prebuilt Linux x64)** | — | — | — | — | — | Verified runnable via `uv` CUDA 13 runtime shim (`/tmp/cu13` -> `nvidia-cuda-runtime`/`nvidia-cublas`); requires 32.02 GiB `.basalt` pack |

## Key SM 12.0 Engineering Wins

1. **Strictly-Downward `GSQ-RCO-Sub10G-MTP` (`scripts/build_gsq_sub10g_mtp.sh`):** Starts from BF16-calibrated `GSQ-RCO-IQ2_S`, preserves 32 already-compact MoE tensors + all dense/GDN/QSA/HC + `blk.40` Native MTP (`Q4_K`) untouched (`COPY`), quantizes only oversized `IQ3_S`/`IQ2_S` experts downward with Unsloth imatrix + `token_embd -> Q4_K` (CPU-offloaded `-ot token_embd=CPU`) + `output.weight -> Q4_0`. Cuts GPU weights from **12.46 GiB -> 9.34 GiB (-3.12 GiB)** while fixing `L4-Fast`'s 64K NIAH failure!
2. **SM 12.0 `MMID_MAX=0` (`ggml/src/ggml-cuda/mmvq.cu`):** Routes `IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` `MUL_MAT_ID` to Blackwell `mmq-few` tensor cores (`+17` to `+26%`).
3. **Target Backend Sampling (`-bs`):** Eliminates 5–6 MB/step FP32 logit D2H copies and 248K-vocab CPU argmax (`+10 tok/s`).
4. **FlashHead MTP Sidecar (`models/FlashHead/gsq-rco-c1024-m243.fh.gguf`, 4.95 MiB, `PROBES=32`):** Cuts 4× sequential MTP draft LM-head reads by 32× with zero target verification quality loss (`+13` to `+20 tok/s`, pushing `CODE_EDIT_1K` to **`270.62 tok/s`**).

## Quick Launch

```bash
# Flagship 270+ tok/s (256K capacity, ~11.0 GiB process VRAM)
LLAMA_FLASHHEAD_PATH=$PWD/models/FlashHead/gsq-rco-c1024-m243.fh.gguf \
LLAMA_FLASHHEAD_PROBES=32 LLAMA_KV_RESIDENT=8192 \
GGML_CUDA_SM120_MMVQ_MAX_Q2K=1 GGML_CUDA_SM120_MMVQ_MAX_Q4_0=1 \
GGML_CUDA_SM120_MMVQ_MAX_Q6K=1 GGML_CUDA_SM120_MMID_MAX=0 \
./engines/llama.cpp/build-sm120/bin/llama-server \
  -m models/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf \
  -c 262144 -ngl 99 -ncmoe 0 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  -b 512 -ub 256 -np 1 -bs -ot "token_embd=CPU" \
  --spec-type draft-mtp --spec-draft-n-max 4

# Strict <10 GB process VRAM (~9.9 GiB, 256K capacity, 168 tok/s): add `-ncmoe 8 --moe-cache-mib 256`
```
