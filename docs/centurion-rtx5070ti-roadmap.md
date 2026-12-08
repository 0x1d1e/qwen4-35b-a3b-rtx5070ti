# Project Centurion — RTX 5070 Ti Roadmap (`270.6 -> 300+ tok/s`)

- **Machine:** RTX 5070 Ti 16GB (`sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300 W TDP), i7-14700F, 48 GB RAM, WSL2 Linux 6.18.
- **Provenance:** Synced from [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) @ `80938ab3a9fdf137765dce69ec744ec3f9f77aa5`.

## Completed Milestones

- [x] **SM 12.0 Build & Self-Contained `NVFP4`** (`fd5df08`): Unit-scale Blackwell FP4 tensor-core execution without sidecar `.scale` tensors (`69.5 -> 138.4 tok/s`).
- [x] **SM 12.0 `MMVQ -> MMQ` & `MMID_MAX=0` Crossovers** (`b54bb8b`, `d6713b1`): Unlocked `mmq-few` tensor cores for `IQ1_M`/`IQ2_*` MoE (`+17%` to `+26%`).
- [x] **Native MTP + Target Backend Sampling (`-bs`)** (`15f7bcf`, `f733568`): Beat DFlash2 by `+45 tok/s` (`246.85 tok/s`, zero extra drafter VRAM).
- [x] **Strictly-Downward `GSQ-RCO-Sub10G-MTP` + FlashHead(32)** (`f733568`): Cut GPU weights to `9.34 GiB` (`-3.12 GiB`), hit **`270.62 tok/s`** (`246.93` wall), **`225.44` sustained 2K**, and **8K/32K/64K NIAH PASS**.
- [x] **Strict `<10 GB` Process VRAM Preset** (`a6b1ffe`): **`168.11 tok/s`** (`155.89` wall) @ `~9.9 GiB` process VRAM, 256K capacity, `138 W`.
- [x] **`uv` CUDA 13 Shim for Basalt `v0.7.1`** (`7768c95`): Runs Basalt on CUDA 12.9 host via `/tmp/cu13` (`nvidia-cuda-runtime`, `nvidia-cublas`).

## Remaining Path to `300+` Sustained TPS & `<10 GB` Resident

1. **Eliminate `splits=2` inside `qwen4exp::graph_mtp`:** Profile shows `async=0.79ms + sync=1.95ms = 2.74ms` per MTP call. Keeping `h_nextn` and MTP token embedding lookup fully device-resident removes the mid-step CPU-GPU split across all 4 sequential draft calls (`~3.0 ms/cycle` saved -> `+30` to `+40 tok/s`).
2. **Shrink `ctx_dft` 256K KV & compute scratch (`-1.0 GiB` VRAM):** Cap MTP draft KV window (like Basalt's `--mtp-window 32768`) instead of allocating a full 256K draft KV + indexer cache (`640 MiB` -> `80 MiB`), pushing `-ncmoe 0` flagship from `~11.0 GiB` straight under **`10.0 GiB` process VRAM** with zero speed loss.
3. **Full Verification:** Run `scripts/bench_basalt_v071.py` once `Qwen4-35B-A3B-NVFP4.basalt` finishes downloading, plus `128K/256K` occupied NIAH and `eval_lcb_v6.py`.
