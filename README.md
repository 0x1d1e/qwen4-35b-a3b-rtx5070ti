# qwen4-35b-a3b-rtx5070ti

Serving **Qwen4-35B-A3B** (256 experts, 30 GDN + 10 QSA layers, 248K vocab) on a single **RTX 5070 Ti 16 GB** (`sm_120a`, 896 GB/s GDDR7) with zero host-RAM expert spilling and bit-exact greedy parity (`temp=0`).

Throughput moves from **`69.5 tok/s`** (`llama.cpp` `Q4_K_M` baseline) to **`424.5 tok/s`** (`415.9` wall on `CODE_EDIT_1K`, `10.70 GiB` VRAM) and **`402.3 tok/s`** under a strict `<= 10.0 GiB` budget (`9.93 GiB` VRAM).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Qwen4-35B-A3B RTX 5070 Ti Decode Throughput" src="assets/benchmarks-dark.svg" width="920">
  </picture>
</p>

## Results

Measured on RTX 5070 Ti 16 GB (`sm_120a`), i7-14700F, 48 GB RAM, WSL2 Linux 6.18. All runs use `temp=0`, `enable_thinking=false`, and committed output tokens only. Process VRAM is the live `nvidia-smi` `before`/`after` delta (`1 GiB = 1024 MiB`). Occupied-context NIAH recall is verified through **248K** (`8K`, `32K`, `64K`, `96K`, `120K`, and `248K` — `100% PASS` on `qwen4fast` `int4` KV; `8K`–`64K` on `llama.cpp` `sub10g`).

| Preset / Engine | Context | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | `SUSTAINED_2K` (Wall) | Process VRAM | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`qwen4fast`** (`qwen4_fast_iq` SM 12.0 + `IQ1_S` fix, `Sub10G-MTP`, DFlash2 `Q8_0`) | 128K / 256K | **380.4** (376.2) | **424.5** (128K) / **421.7** (256K) | **359.9** (357.3) | **10.70–11.44 GiB** | 8-warp MoE + `RPHW=4/2`, 248K NIAH PASS, 0-diff |
| **`qwen4fast-sub10g`** (`qwen4_fast_iq`, `Sub10G-MTP`, DFlash2 `Q4_0`) | 16K | — | **402.3** (393.6) | — | **9.93 GiB** | Strict `<= 10.0 GiB`, 0-diff parity |
| **`flagship`** (`llama.cpp` `54998c4`, `Sub10G-MTP`, DFlash2 `Q8_0`, `HYBRID_COPY=1`) | 128K / 256K | 230.6 (210.0) | 357.3–360.9 (293.2) | 350.9 (128K) / 347.4 (256K) | 10.13–10.65 GiB | `AGENTIC_EDIT`: **555.5** (`12.87 ms/cyc`) |
| **`sub10g`** (`llama.cpp`, `Sub10G-MTP`, DFlash2 `Q4_0`, `token_embd=CPU`) | 128K | 189.0 (174.3) | 330.3 (291.4) | 333.4 (314.5) | **9.87 GiB** | Strict `<= 10.0 GiB`, 64K NIAH PASS |
| **`quality`** (`llama.cpp`, `GSQ-RCO-IQ2_S`, DFlash2 `Q8_0`) | 256K | 224.6 (206.3) | 312.2 (278.6) | 328.6 (316.0) | 13.51 GiB | BF16-calibrated `GSQ-RCO`, `dl=5.31` |
| Basalt `v0.7.1` (`NVFP4`, `spec=8`, `+8.0 GiB` RAM spill) | 256K | 253.9 (243.5) | 348.2 (323.0) | 358.0 (346.4) | ~14.3 GiB | Reference (`205 MiB` VRAM free) |
| Strata `0.1.75.1` (`Q4_K_M`, `--spec 2`) | 16K | 123.7 (97.5) | 140.3 (105.9) | — | ~13.6 GiB | Reference |
| `llama.cpp` `Q4_K_M` (`-ncmoe 40`, no draft) | 128K | 71.0 | 69.5 | — | ~13.9 GiB | Baseline |

## Quick Start

```bash
# 1. Build vendored llama.cpp for sm_120a (12-core cap)
./scripts/build.sh

# 2. Optional: build patched qwen4_fast_iq (required for qwen4fast presets)
./scripts/setup_qwen4_fast.sh

# 3. Serve OpenAI-compatible API on http://127.0.0.1:8080/v1
./scripts/launch.sh qwen4fast        # 10.70 GiB, 424.5 CODE_EDIT_1K / 380.4 RUST_1K (128K ctx)
./scripts/launch.sh qwen4fast-sub10g #  9.93 GiB, 402.3 CODE_EDIT_1K (16K ctx)
./scripts/launch.sh flagship         # 10.56 GiB, 360.9 CODE_EDIT_1K / 555.5 AGENTIC_EDIT (256K ctx)
./scripts/launch.sh sub10g           #  9.87 GiB, 333.4 SUSTAINED_2K (128K ctx)
./scripts/launch.sh quality          # 13.51 GiB, official GSQ-RCO-IQ2_S (256K ctx)
```

## Documentation & Provenance

- **Technical report, kernel analysis, negative results & Wave 1C–42 ledger:** [`docs/report.md`](docs/report.md)
- **Raw benchmark JSONs:** [`benchmarks/`](benchmarks/)
- **Upstreams:** [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) (`80938ab`) and [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (patched via [`patches/qwen4_fast_iq1s.patch`](patches/qwen4_fast_iq1s.patch))
