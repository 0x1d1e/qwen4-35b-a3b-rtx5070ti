# Pushing Qwen4-35B-A3B from 69.5 to 406.8 tok/s on a Single 16 GB Blackwell GPU

*Hardware: NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300 W TDP), Intel Core i7-14700F, 48 GB RAM, WSL2 Linux 6.18, driver `615.78.05`, CUDA toolkit `12.9` / UMD `13.4`.*

---

## Abstract

Serving a 35B-parameter sparse hybrid model (`Qwen4-35B-A3B`: 256 routed experts, 30 Gated DeltaNet layers, 10 QSA attention layers, 248K vocabulary, Per-Layer Embeddings) inside 16 GB of VRAM without host-RAM spilling exposes a sequence of distinct bottlenecks: weight footprint, draft-target representation mismatch, host-side CUDA graph launch overhead, sub-warp MoE kernel under-utilization, and runtime scheduling latency. Addressing each bottleneck in order raises greedy (`temp=0`) decode throughput on `CODE_EDIT_1K` from **69.5 tok/s** (`llama.cpp` `Q4_K_M` baseline) to **360.9 tok/s** in `llama.cpp` (`555.5 tok/s` on `AGENTIC_EDIT`, `256K` context, `10.56 GiB`) and **406.8 tok/s** (`399.0` wall) in a patched zero-`ggml` CUDA mega-graph engine (`qwen4_fast_iq`, `128K` context, `10.70 GiB`), with **402.3 tok/s** under a strict `<= 10.0 GiB` process VRAM cap (`9.93 GiB`). Every reported configuration passes bit-exact `0-diff` greedy parity against non-speculative decoding.

---

## 1. Accounting & Physical Framing

Speculative decode throughput is governed by a two-term identity:

$$\text{TPS} = \frac{d_l}{t_{\text{cycle}}}$$

where $d_l$ is the mean committed tokens per verification step (`1 + accepted_draft_tokens`) and $t_{\text{cycle}}$ is the wall-clock time for one draft + target verification + commit cycle. Optimizing either term in isolation hits diminishing returns quickly: high $d_l$ is wasted if target verification stalls on host syncs or idle warp lanes, and fast kernels are wasted if the drafter reads the wrong hidden state.

All runs in this report enforce three measurement rules:

1. **Committed tokens only:** `temp=0`, `enable_thinking=false`. `decode` is engine-reported decode TPS; `wall` is `output_tokens / wall_seconds`.
2. **Live process VRAM:** `before`/`after` `nvidia-smi` delta in `MiB` and `GiB` (`1 GiB = 1024 MiB`), with no hardcoded desktop offsets.
3. **Zero-diff parity:** Every kernel, graph, or speculative optimization must match non-speculative target output token-for-token at `temp=0` before it is kept.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/progression-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/progression-light.svg">
    <img alt="Engineering Progression from 69.5 to 406.8 tok/s" src="../assets/progression-dark.svg" width="920">
  </picture>
</p>

*Figure 1. Cumulative `CODE_EDIT_1K` decode throughput across Waves 1C–40 on RTX 5070 Ti 16 GB. Each step removes a specific measured bottleneck rather than trading away determinism or resident context.*

---

## 2. Five Mechanistic Interventions

### 2.1 Strictly-Downward Precision Allocation (`GSQ-RCO-Sub10G-MTP`)

Standard `Q4_K_M` overflows 16 GB VRAM, forcing `-ncmoe 40` host offloading and capping baseline decode at `69.5 tok/s`. Early attempts to shrink the model by double-quantizing `Q4_K_M` down to `L4-Fast-NVFP4` (Wave 6) reached `201.9 tok/s` but failed 64K needle-in-a-haystack recall. Quantization error compounded across the second pass.

Starting instead from BF16-calibrated `GSQ-RCO-IQ2_S` (`12.46 GiB` GPU weights) and applying a strictly-downward allocation (`scripts/build_gsq_sub10g_mtp.sh`, `scripts/gsq_sub10g_mtp_types.txt`) solved both capacity and recall:

- **Preserved untouched:** all dense attention, Gated DeltaNet, shared expert, hyper-connection tensors, `blk.40` Native MTP (`Q4_K`), and 32 already-compact MoE tensors.
- **Quantized downward only:** oversized `IQ3_S` and `IQ2_S` routed expert tensors.

GPU weight footprint dropped from **`12.46 GiB` to `9.34 GiB` (`-3.12 GiB`)**, leaving room for 128K–256K `q4_0`/`int4` KV cache and DFlash2 drafter weights inside `10.56–10.70 GiB` (or `9.87–9.93 GiB` with `token_embd` on CPU/UVA) while passing 100% of 8K, 32K, and 64K occupied NIAH checks.

### 2.2 Draft-Target Representation Alignment (`hc_mix`)

Initial DFlash2 integration in `llama.cpp` (`qwen4exp.cpp`) stalled at `d_l = 3.06` (`225.4 tok/s` on `SUSTAINED_2K`), well below competitor engines. Inspecting the hidden-state tap revealed a representation mismatch:

- Upstream `qwen4exp.cpp` fed `hc_stream_mean(res_hc)` into RadixArk's DFlash2 drafter.
- DFlash2 was trained on `attn_mix.cur`, the post-hyper-connection read mixture.

Switching that single tensor tap (Wave 19B) raised average draft length from `3.06` to **`4.80–5.31`** (exceeding Basalt's `4.30`) and lifted `SUSTAINED_2K` from `225.4` to **`317.0 tok/s` (`+36%`)** with no change in model weights or kernel FLOPs.

### 2.3 Host Launch & Synchronization Overhead (`llama.cpp`)

At Wave 21B (`GSQ-RCO-IQ2_S`, `d_l = 5.31`, `328.6 tok/s`), dividing $d_l$ by TPS gave `16.16 ms/cycle`, while GPU kernel execution accounted for only `~14.5 ms`. Tracing host calls exposed `~1.7 ms/cycle` of CPU-side stalls:

1. **Graph splitting (`GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `-0.57 ms/cycle`):** Default chunking split each verification step into `16.5` `cudaGraphLaunch` calls. Disabling chunking collapsed this to `2` launches/cycle.
2. **Synchronous H2D staging (`GGML_CUDA_ASYNC_SET_TENSOR=1`, `-0.83 to -0.90 ms/cycle`):** `set_tensor` issued `39.5` blocking `cudaStreamSynchronize` calls/cycle (`0.901 ms`). Replacing them with a 4 MiB pinned H2D ring buffer and `cudaStreamWaitEvent` cut `set_inp` to `0.206 ms` (`+20 tok/s`).
3. **Host-gather PLE (`splits=1`, `-690 MiB` VRAM):** Moving Per-Layer Embedding lookup to host gather kept the entire target step inside a single CUDA graph.
4. **Determinism fix (`mmf.cuh`):** `split_k=4` floating-point `atomicAdd` on `ssm_beta_alpha` caused non-deterministic `temp=0` divergence across identical runs. Gating it off restored bit-exact `0.00000000` max logprob difference across rollbacks and context boundaries (`8ed1c60`).

Together these pushed `llama.cpp` to `352.2 tok/s` (`CODE_EDIT_1K`) and `350.9 tok/s` (`SUSTAINED_2K`) at `256K` context (`14.23 ms/cycle`).

### 2.4 SM 12.0 MoE Kernel Geometry & Register Hoisting (`mmvq.cu`)

Profiling `batch=8` target verification (`pp8`) in `ggml-cuda/mmvq.cu` revealed two bandwidth inefficiencies specific to Qwen4's MoE dimensions:

- **Half-warp `ffn_down_exps` (`7cdee67`):** Qwen4's routed expert intermediate width is `K=512`. Standard 32-lane warps left half their lanes idle on `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, and `IQ2_S`. A 16-lane half-warp kernel (`mul_mat_vec_q_moe_halfwarp`) with per-quant `rows_per_block` (`rpb=4` for `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, `rpb=2` for `IQ2_S`) reduced `llama-bench pp8` from `13.76` to **`10.78 ms` (`-27.6%`)** on `Sub10G-MTP` and `14.77` to **`11.19 ms` (`-32.0%`)** on `GSQ-RCO-IQ2_S`.
- **Register-hoisted `y_q8_1` + `LLAMA_HYBRID_COPY=1` (`54998c4`):** Hoisting `block_q8_1` loads once across `gate+up` (`rpb=4`, `vec_dot_iq*_q8_1_reg`) eliminated 8x redundant `y` loads and `IQ1_M` `sumy` `dp4a` recomputation, reaching **`360.88 tok/s`** (`14.25 ms/cycle`) on `CODE_EDIT_1K`. Enabling `LLAMA_HYBRID_COPY=1` (strict `b=8`, skipping DFlash2 on 5-gram prompt matches) dropped cycle time to **`13.97 ms/cycle`** and lifted `AGENTIC_EDIT` to **`555.49 tok/s` (`12.87 ms/cycle`)**.

### 2.5 Zero-`ggml` Mega-Graph & the Silent `IQ1_S` Bug (`qwen4_fast_iq`)

Even after optimizing `mmvq.cu`, `llama.cpp`'s `ggml_backend_sched` still left `~4 ms/cycle` on the table compared to a fused single-graph runtime. Testing [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast) on our `GSQ-RCO-IQ2_S` and `Sub10G-MTP` weights confirmed the latency floor, and exposed a silent correctness bug:

- **Root cause of upstream parity failure:** `DISPATCH_GGML_TYPE` in `kernels_iq_sm86.cuh` omitted `GGML_TYPE_IQ1_S` (type 19). All six `IQ1_S` MoE tensors (`blk.{1,4,5}.ffn_{gate,up}_exps`) fell through to `default: break;`, leaving `d_moe_inter_q8` uninitialized and producing non-deterministic `temp=0` output (`0/256` parity).
- **Fix (`patches/qwen4_fast_iq1s.patch`, `9f8fd46`):** Added `block_iq1_s`, `dot256_sub8_iq1_s`, and `dequant256_warp32_to_half`, restoring **`256/256` exact `0-diff` parity**.
- **Cycle breakdown (Wave 40, `Sub10G-MTP` + `DFlash2 Q8_0`, `BF16` `token_embd` in 0-VRAM UVA RAM):**
  - `T=1` dense: `6.68 ms`
  - `T=8` verify: `7.86 ms`
  - `DFlash2` draft: `1.28 ms`
  - `DF+Verify` mega-graph: **`9.72 ms`** (`+ 0.47 ms` commit = **`10.19 ms/cycle`**)

This reached **`406.8 tok/s` decode (`399.0` wall)** on `CODE_EDIT_1K` and **`364.0 tok/s`** on `RUST_1K` at `10.70 GiB` VRAM (`128K` context), and **`402.3 tok/s` (`393.6` wall)** at **`9.93 GiB`** (`16K` context, `DFlash2 Q4_0`).

---

## 3. Engine Trade-offs

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-light.svg">
    <img alt="Qwen4-35B-A3B RTX 5070 Ti Engine Comparison" src="../assets/benchmarks-dark.svg" width="920">
  </picture>
</p>

*Figure 2. Decode throughput across `CODE_EDIT_1K` and `RUST_1K` for `qwen4_fast_iq`, `llama.cpp`, Basalt `v0.7.1`, and Strata `0.1.75.1`. Both `qwen4fast` and `llama.cpp` flagship keep 100% of active weights in VRAM (`0` RAM experts), whereas Basalt spills `8.0 GiB` to host RAM and leaves `205 MiB` VRAM free.*

Neither engine dominates every workload yet:

- **`qwen4_fast_iq` leads raw cycle latency (`9.72 ms` vs `13.97 ms`):** fastest on `CODE_EDIT_1K` (`406.8` vs `360.9`) and `RUST_1K` (`364.0` vs `230.6`).
- **`llama.cpp` (`flagship`) leads long-context and high-reuse workloads:** supports `256K` context, maintains higher acceptance on `SUSTAINED_2K` (`350.9` vs `296.2`), and reaches `555.5 tok/s` on `AGENTIC_EDIT` via `LLAMA_HYBRID_COPY=1`.

---

## 4. Negative Results & Falsified Hypotheses

Every intervention below was implemented, benchmarked on the same hardware, and reverted after measurement showed a regression or parity failure.

| Hypothesis / Intervention | Measured Outcome | Root Cause |
|---|---|---|
| `b=12` 2-slot graph + `LLAMA_SUFFIX_EXTEND=1` | `-140.8 tok/s` (`56.23 ms/cyc`), parity fail | `b=12 > MMVQ_MAX_BATCH_SIZE (8)` drops `IQ1_M` to `F16+cuBLAS` + 35 graph reallocs |
| `Q8_0` multi-col `MMVQ` fusion (`fusion.cu`) | `+6.95 ms` `pp8` regression (`10.88 -> 17.83 ms`) | Register spill at `ncols_dst=8` |
| 2-stream `MoE \|\| shexp` (`CONCURRENT_FFN=1`) | Parity fail, net-flat latency | `ggml_cuda_pool` scratch buffer aliasing across streams |
| `mmvf.cu` thin F32/BF16 override | `-0.6 to -2.1 ms/cyc` regression | Slower inside captured CUDA graphs |
| `ecospec` variable draft buckets (`k=1,3,7`) | `-114.9 tok/s` (`237.4` vs `352.2`) | CUDA graph bucket thrashing outweighs saved draft compute |
| `d2t40k` pruned DFlash2 vocab | `-0.79 d_l` | Lower draft acceptance than full-vocab `Q8_0`/`Q4_0` |
| `NVFP4` dense + `blk.40` MTP `q2_K` | `-29 to -34 tok/s` | `MMVQ_MAX_NVFP4=0` penalized `b=1` MTP; `q2_K` dropped acc `82.5% -> 73.8%` |

---

## 5. Verification Receipts

All parity runs execute at `temp=0` against non-speculative (`nospec`) target decoding:

- **`llama.cpp` determinism (`8ed1c60`):** `nospec` (3/3 runs) + `-ot token_embd=CUDA0` host-gather PLE produced 4/4 identical MD5s (`f8f55886f6437bc0ae1ebd7169123087`).
- **`llama.cpp` DFlash2 rollback parity:** Run A vs Run B over 256 tokens (62 rollbacks, `acc=192/434`): `exact_text=True`, `max_lp_diff=0.00000000`.
- **Context-boundary shift:** `-c 1024`, `prompt_n=518`, `n_pred=506`, `truncated=1`, `acc=387/784`: `exact_match=True`.
- **Kernel & copy equivalence:** `async_h2d` vs `sync_h2d`, `hw=1 rpb=4` vs `hw=0 rpb=2`, and `hybrid_b8` vs `base_b8`: `exact_match=True`.
- **`qwen4_fast_iq` `IQ1_S` parity (`patches/qwen4_fast_iq1s.patch`):** `256/256` exact match (`ns1 == ns2 == df1 == df2 == hybrid`) on `rust_1k` (`B<=64`), `code_edit_1k` (`B=124`), and `Sub10G-MTP + DFlash2 Q8_0` (`wave40`).
- **Occupied NIAH (`GSQ-RCO-Sub10G-MTP`, `wave14_verify_sub10g.json`):** `8K` (`SAPPHIRE-7419`), `32K` (`COBALT-8832`), and `64K` (`OBSIDIAN-5194`) all pass (`3/3`).

---

## 6. Open Questions

1. **Closing the `4.25 ms/cycle` gap between engines:** Either port `qwen4_fast_iq`'s `7.86 ms` `T=8` verify / fused mega-graph into `llama.cpp`, or add `256K` context and `LLAMA_HYBRID_COPY` 5-gram bypass to `qwen4_fast_iq`.
2. **`SUSTAINED_2K` acceptance drop on `qwen4_fast_iq`:** `qwen4_fast_iq` drops mean acceptance from `4.76` (`CODE_EDIT_1K`) to `3.63` (`SUSTAINED_2K`, `296.2 tok/s`), whereas `llama.cpp` holds `4.89–5.31` (`350.9 tok/s`). Isolating why long free-form generation diverges in draft acceptance is the cleanest path to `>= 380 tok/s` sustained 2K.

---

## Appendix: Complete Wave 1C–40 Ledger

Raw JSON receipts live in [`benchmarks/`](../benchmarks/).

| Wave / Commit | Configuration | Ctx | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | `SUSTAINED_2K` (Wall) | Process VRAM | Power | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Wave 40 (`94e7d84`) | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, `BF16` UVA `embed`, DFlash2 `Q8_0`, `int4` KV) | 128K | **364.0** (360.0) | **406.8** (399.0) | 296.2 (294.4) | **10.70 GiB** (`10,961 MiB`) | 189.2 W | `wave40_qwen4_fast_sub10g_dfq8_128k.json` |
| Wave 40 (`94e7d84`) | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, DFlash2 `Q4_0`, `int4` KV) | 16K | — | **402.3** (393.6) | — | **9.93 GiB** (`10,165 MiB`) | 190.3 W | `launch.sh qwen4fast-sub10g` |
| Wave 39 | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, DFlash2 `Q4_0`, `int4` KV) | 128K | **367.4** (363.4) | 401.0 (393.3) | 296.5 (294.7) | 10.58 GiB (`10,839 MiB`) | 192.2 W | `wave39_qwen4_fast_sub10g_128k.json` |
| Wave 38 (`9f8fd46`) | `qwen4_fast_iq` + `IQ1_S` fix (`GSQ-RCO-IQ2_S`, DFlash2 `Q4_0`, `int4` KV) | 128K | 281.2 (278.9) | 398.8 (391.3) | 282.5 (280.7) | 12.84 GiB (`13,151 MiB`) | 196.3 W | `wave38_qwen4_fast_iq2s_128k.json` |
| Wave 37 (`54998c4`) | `llama.cpp` `flagship` (`hw=1`, `rpb=4`, `reg-hoist`, `HYBRID_COPY=0`) | 128K | — | 360.88 (287.82) | 341.61 (320.83) | 10.56 GiB | 172 W | `AGENTIC_EDIT`: 499.73 (`14.25 ms/cyc`) |
| Wave 37 (`54998c4`) | `llama.cpp` `flagship` (`LLAMA_HYBRID_COPY=1`) | 256K | — | 357.28 (293.24) | — | 10.56 GiB | 172 W | `AGENTIC_EDIT`: **555.49** (`12.87 ms/cyc`) |
| Wave 32 (`8ed1c60`) | `llama.cpp` `flagship` (`CHUNK_SIZE=0` + `ASYNC_SET_TENSOR=1`) | 256K | 230.59 (210.00) | 352.22 (301.40) | **350.93** (330.51) | 10.56 GiB | 172 W | `wave32_37_baremetal_audit.json` |
| Wave 31 | `llama.cpp` `sub10g` (`Sub10G-MTP`, DFlash2 `Q4_0`, `token_embd=CPU`) | 128K | 189.0 (174.3) | 330.33 (291.4) | 333.43 (314.5) | **9.87 GiB** (`10,103 MiB`) | 168 W | `wave31_sub10g_300tps.json` |
| Ref (`wave18`) | Basalt `v0.7.1` (`NVFP4.basalt`, `spec=8`, `q4_0` KV, `+8.0 GiB` RAM) | 256K | 253.90 (243.46) | 348.20 (322.97) | 358.00 (346.40) | ~14.3 GiB (`15,631 MiB` tot) | 186.1 W | `wave18_basalt_v071_256k.json` |
| Wave 21B | `llama.cpp` `quality` (`GSQ-RCO-IQ2_S`, DFlash2 `Q8_0`) | 256K | 224.56 (206.33) | 312.22 (278.60) | 328.58 (315.95) | 13.51 GiB | 172.5 W | `wave21b_ram_warmed.json` |
| Wave 19B | `Sub10G-MTP` + DFlash2 `hc_mix` fix (`Q8_0`) | 256K | 217.34 (197.24) | 315.33 (285.16) | 316.97 (304.62) | 12,665 MiB tot | 172.5 W | `wave19b_df2_hcmix.json` |
| Wave 14 | `Sub10G-MTP` + Native MTP (`n_max=4`, FlashHead 32) | 256K | 186.36 (170.00) | 270.62 (246.93) | 225.44 (210.07) | 12,606 MiB tot | 174.7 W | `wave14_sub10g_270tps.json` |
| Wave 12 | `GSQ-RCO-IQ2_S` + Native MTP (`n_max=5`, FlashHead 32) | 256K | 183.77 (169.87) | 259.76 (245.20) | — | 15,163 MiB tot | 193.9 W | `wave12_sub10g_flashhead.json` |
| Wave 6 | `L4-Fast-NVFP4` + DFlash2 `Q4_0` (`MMID_MAX=4`) | 256K | 153.08 (142.56) | 201.89 (188.09) | — | ~10.5 GiB | 163.2 W | `wave6_l4_200_and_sub10g.json` (64K NIAH FAIL) |
| Wave 1C | `NVFP4-Q2K` (`-ncmoe 0`, no draft) | 128K | 138.67 | 138.39 | — | 14,664 MiB tot | 146.2 W | `wave1c_sm120_nvfp4.json` |
| Ref | Strata `0.1.75.1` (`Q4_K_M`, `--spec 2` MTP, `int8` KV) | 16K | 123.70 (97.54) | 140.30 (105.90) | — | ~13.6 GiB | 175.2 W | Reference |
| Base | `llama.cpp` `Q4_K_M` (`-ncmoe 40 --moe-cache-mib 10240`, no draft) | 128K | 71.01 | 69.48 | — | ~13.9 GiB | 124.7 W | `wave1c_sm120_nvfp4.json` |
