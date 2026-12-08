# Project Centurion — RTX 5070 Ti Roadmap (Completed & Frontier)

- **Machine:** RTX 5070 Ti 16GB (`sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300 W TDP), i7-14700F (builds capped at `-j12`), 48 GB RAM, WSL2 Linux 6.18.
- **Provenance:** Built on [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) @ `80938ab3a9fdf137765dce69ec744ec3f9f77aa5` (untouched).

## Completed Milestones (`69.5 -> 406.8 tok/s`)

- [x] **SM 12.0 Build & Self-Contained `NVFP4`** (`fd5df08`): Blackwell FP4 tensor-core execution without sidecar scales (`69.5 -> 138.4 tok/s`).
- [x] **SM 12.0 `MMVQ -> MMQ` & `MMID_MAX=0` Crossovers** (`b54bb8b`, `d6713b1`): Unlocked `mmq-few` tensor cores for `IQ1_M`/`IQ2_*` MoE (`+17%` to `+26%`).
- [x] **Strictly-Downward `GSQ-RCO-Sub10G-MTP` + FlashHead(32)** (`f733568`): Cut GPU weights `12.46 -> 9.34 GiB` (`-3.12 GiB`), 8K/32K/64K NIAH PASS.
- [x] **`qwen4exp.cpp` DFlash2 `hc_mix` Fix** (`wave19b`): Fixed `hc_stream_mean(res_hc)` -> `attn_mix.cur`, jumping `dl` `3.06 -> 4.80–5.31` (`315.3 -> 323.2 tok/s`).
- [x] **Single-Graph (`CHUNK_SIZE=0`) + 4 MiB Async H2D Ring + `mmf.cuh` Determinism** (`8ed1c60`): Eliminated `39.5` syncs/cycle & `16.5 -> 2` graph launches/cycle (`352.2` `CODE_EDIT_1K`, `350.9` 2K, 100% 0-diff parity).
- [x] **Strict `<=10.0 GiB` Sub10G Target Crushed** (`wave31` & `wave40`): `330.3` / `333.4` (`9.87 GiB`, `llama.cpp`) and **`402.3` / `393.6` wall** (`9.93 GiB`, `qwen4_fast_iq`).
- [x] **Custom `mmvq.cu` Half-Warp `ffn_down_exps` + `y_q8_1` Register Hoist + `HYBRID_COPY=1`** (`7cdee67`, `54998c4`): **`360.9`** `CODE_EDIT_1K` (`13.97 ms/cyc`, beats Basalt `348.2`) & **`555.5`** `AGENTIC_EDIT` (`12.87 ms/cyc`).
- [x] **Patched `qwen4_fast_iq` (`IQ1_S` Fix) + `Sub10G-MTP` + `DFlash2 Q8_0`** (`9f8fd46`, `94e7d84`, `d17c962`): **`9.72 ms` DF+Verify mega-graph**, **`406.8` decode / `399.0` wall** `CODE_EDIT_1K`, **`364.0`** `RUST_1K`, 100% 0-diff parity.
- [x] **`llama.cpp` Repo Diet** (`e293f7e`): Stripped 17 dead backends, docs/markdowns, tests, examples, and stubbed `mtmd` (`-185 MB`, `-1.05M` lines).

## Remaining Frontier

1. **Port `qwen4_fast_iq`'s `7.86 ms` `T=8` Verify / Mega-Graph into `llama.cpp` (or add `256K` ctx + `AGENTIC_EDIT` hybrid-copy parity to `qwen4_fast_iq`):** `llama.cpp` still leads `SUSTAINED_2K` (`350.9` vs `296.2`) and `AGENTIC_EDIT` (`555.5`), while `qwen4_fast_iq` leads raw `DF+Verify` cycle latency (`9.72 ms` vs `13.97 ms`).
2. **Sustained 2K `>=380` on `qwen4_fast_iq`:** Investigate why `qwen4_fast_iq` drops `acc` from `4.76` (`CODE_EDIT_1K`) to `3.63` (`SUSTAINED_2K`) vs `llama.cpp`'s `4.89–5.31`.
