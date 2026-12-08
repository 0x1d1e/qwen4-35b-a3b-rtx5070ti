# Project Centurion — RTX 5070 Ti 16GB (SM 12.0) Roadmap to 300+ Sustained TPS (<10 GB VRAM Target)

- **Target Hardware:** NVIDIA GeForce RTX 5070 Ti 16GB (Blackwell `sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300W TDP), Intel Core i7-14700F (28 threads, AVX2/VNNI), 48 GB RAM, WSL2 Linux 6.18.
- **Reference Provenance:** `https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050` synced through commit **`03ab48427685ac391b4763b14a383a5beaad79d1`** (original repo preserved untouched; prior baseline `ad00856d8f1d9c546050d5778c6e28c1d72aa05e`).
- **Inherited Verified Lessons from RTX 3050 (`03ab484`):**
  - **Keep:** `L2-A Lightcone-MoE` (`LLAMA_LIGHTCONE_MOE=1 LLAMA_LIGHTCONE_MOE_H2D=0`: `-6.4%` PCIe, `+6.35%` TPS, `+0 MiB` VRAM), Tiered QSA Hot KV (`LLAMA_KV_RESIDENT=16384`–`65536` for 256K capacity), `L4 Lightcone-Quant` 40-layer perturbation-amplification bit allocation (`L4-Balanced` `8,216 MiB`, `L4-Fast` `7,604 MiB`, `L4-Turbo` `6,924 MiB` MoE).
  - **Skip / Rejected:** `L1 Lightcone-Spec`, `L2-B/C` async H2D prefetch, `L3 Lightcone-KV` (`-6.5%` at 65K, `+24 MiB` VRAM), `-ctk/-ctv iq4_nl`, `--moe-prefetch-depth 2`, `--moe-cache-cpu-share > 0`, `cache-governor.py`.

---

## Sub-10 GB VRAM Budget Architecture (`<= 10,240 MiB` Hard Envelope)

Why `< 10 GB` VRAM is achievable **without** giving up 100% GPU residency (`-ncmoe 0`, zero PCIe stalls):

| Component | Quant / Policy | VRAM Footprint | Notes |
| :--- | :--- | :---: | :--- |
| **Routed MoE Experts (40 × 256)** | **`L4-Fast`** (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`) or **`L4-Turbo`** | `6.76–7.43 GiB` | 100% resident (`-ncmoe 0`), zero PCIe misses; fallback `L4-Balanced` (`8.02 GiB`) or `GSQ-RCO-IQ2_S` (`9.38 GiB`) w/ `--moe-cache-mib 6144` + `L2-A` |
| **Dense / GDN / QSA / Shared Exp / HC** | **Self-Contained `NVFP4`** (`mma.sync.mxf4nvf4`) | `~0.85 GiB` | Native Blackwell SM 12.0 FP4 tensor cores |
| **Output LM Head** | `Q6_K` (or `Q5_K`/`Q4_K` quality-gated) | `0.28–0.42 GiB` | Full 248K target verification (bit-exact greedy) |
| **256K Tiered QSA KV + GDN State** | `q4_0` KV, `LLAMA_KV_RESIDENT=16384` | `~0.35 GiB` | 256K total capacity, 16K hot VRAM ring |
| **DFlash2 Drafter** | `Q4_0` (`223 MiB`) + CPU selector tables | `~0.25 GiB` | `-otd "selector_(predecessor\|successor)\.weight=CPU"` saves `~190 MiB` |
| **CUDA Compute Scratch + Graphs** | Static graph pool (`GGML_CUDA_GRAPHS=1`) | `~0.65 GiB` | Zero reallocs across decode & verify |
| **Total Peak VRAM** | **`L4-Turbo` / `L4-Fast` + `NVFP4` (256K)** | **`9.14–9.95 GiB`** | **Strictly `< 10 GB` VRAM, 100% GPU-resident** |

---

## Measured Progress So Far (RTX 5070 Ti 16GB, `temp=0`, 1K Sustained)

| Milestone / Commit | Config | Context | `RUST_1K` | `CODE_EDIT_1K` | VRAM | Power |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Competitor: **Strata `0.1.75.1`** | `Q4_K_M`, `--spec 2` MTP, `int8` KV | 16K | `123.7` | `140.3` | `15,184 MiB` | `175.2 W` |
| Competitor: **Kinetic `0.1.1`** | `--features cuda` | — | Fails on split GGUF | — | — | — |
| Phase 0 (`4b77f2f`) | `Q4_K_M` (`-ncmoe 40`, no draft) | 128K | `71.01` | `69.48` | `15,509 MiB` | `124.7 W` |
| Wave 1C (`fd5df08`) | `NVFP4+Q2_K` (`-ncmoe 0`, no draft) | 128K | `138.67` | `138.39` | `14,664 MiB` | `146.2 W` |
| Wave 3B (`b54bb8b`) | `NVFP4+Q2_K` + `DF2 Q4_0` (SM120 MMQ) | 128K | **`158.22`** | **`198.82`** | `15,133 MiB` | `161.3 W` |
| Wave 3B Tiered (`b54bb8b`) | `NVFP4+Q2_K` + `DF2 Q4_0` (`KV_RES=65536`) | **256K** | **`156.86`** | **`180.23`** | `15,233 MiB` | `162.0 W` |

---

## Phased Roadmap: `198.8 tok/s` -> `300+ Sustained tok/s` under `10 GB` VRAM

### Phase 1 — SM 12.0 Kernel & Dispatch Closure (`198.8 -> ~240 tok/s`)
1. **Small-Row `F32`/`BF16` -> `MMVF` (`5b2b758`, built):** Fixes `ffn_gate_inp.weight` (`9.39%` GPU time, 8 MMF blocks on 70 SMs) + `indexer.k_proj.weight` (`3.39%`). Target gain: **`+12–18 tok/s`**.
2. **Shape-Aware `NVFP4` Dispatch (`mmvq.cu` / `mmq-few.cu`):** Keep tiny HC projections (`hc_attn_up`, `hc_ffn_up`, `hc_*_down_inject`, `<=512` rows, **`10.8%` GPU time**) on `MMVQ` while keeping large `NVFP4` (`attn_qkv_gate`, `ffn_*_shexp`) on SM 12.0 FP4 `MMQ` + fuse `ffn_gate_shexp`+`ffn_up_shexp`+`SiLU` (`+8.9% + 2.5%` target surface). Target gain: **`+15–25 tok/s`**.
3. **Eliminate PLE CPU Graph Split (`splits=2 -> splits=1`):** Stage the 8-token PLE lookup via pinned async H2D before GPU graph launch so the 40-layer forward pass executes as **one unbroken CUDA graph** (currently `async=3.77ms` CPU-split tax). Target gain: **`+20–35 tok/s`**.
4. **Elementwise / Launch Fusion (`15.8%` GPU time: `UNARY`/`SCALE`/`ADD`/`GLU`/`SET_ROWS`):** Fuse GDN decay/scale/add & QSA norm/rope epilogues for SM 12.0.

### Phase 2 — Sub-10 GB `L4-Lightcone + GSQ-RCO + NVFP4` Hybrid (`~240 -> ~275 tok/s`, `<10 GB VRAM`)
1. **Build `GSQ-RCO-IQ2_S + NVFP4` (`95.3%` BF16 recovery) & `L4-Fast + NVFP4` (`<10 GB` 100% resident):** Replaces naive `Q2_K` (which capped DFlash2 acceptance at `19–29%`) with calibrated GSQ-RCO / L4-Lightcone experts, lifting DFlash2 acceptance back to `50–75%` (`mean len 3.5–5.5` vs `2.4`).
2. **Sub-10 GB VRAM Mode (`LLAMA_KV_RESIDENT=16384`, `-c 262144`):** Keeps full 256K context capacity + 32K max-gen inside **`<= 9.95 GiB`** VRAM.

### Phase 3 — Speculative Decoding & Draft-Vocab Push (`~275 -> 300+ Sustained tok/s`)
1. **DFlash2 Compact Draft-Vocab (`d2t` + frequency-ordered 40K base + 1K dynamic context rows, Basalt-style):** Cuts DFlash2 LM-head cost (`output.weight`, `4.55%` GPU time, 418 MB Q6_K) by **6×** without dropping rare tokens or changing greedy target parity.
2. **EcoSpec + Hybrid Code-Copy Tuning for SM 12.0:** Calibrate `T0`/`c_tok` to SM 12.0's `~8–10 ms` verify latency; verify sustained 2K–4K generation (no short-burst cherry-picking).
3. **Full Verification Gate:** `quality_check.py` (6/6), `eval_lcb_v6.py` (`>=90%` BF16 recovery), 8K/32K/128K/256K occupied NIAH, 32K max-gen stress test, and head-to-head Basalt v0.7.1 + Strata + Kinetic + llama.cpp table.
