# Anatomy of 424.5 tok/s: Serving a 35B Hybrid MoE Inside 16 GB of GDDR7

*Hardware: NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`, 70 SMs, 896 GB/s GDDR7, 48 MiB L2, 300 W TDP), Intel Core i7-14700F, 48 GB RAM, WSL2 Linux 6.18, driver `615.78.05`, CUDA toolkit `12.9` / UMD `13.4`.*

---

## Summary

Serving `Qwen4-35B-A3B` (35B parameters, 256 routed experts, 30 Gated DeltaNet layers, 10 Qwen Sparse Attention layers, 248K vocabulary, Per-Layer Embeddings) on a single 16 GB GPU without host-RAM expert spilling is a sequence of five separable bottlenecks: weight capacity, draft-target representation alignment, host-side graph launch latency, sub-warp MoE kernel geometry, and runtime scheduling overhead.

Removing each bottleneck in order raises greedy (`temp=0`) `CODE_EDIT_1K` throughput by **6.11x**, from **`69.5 tok/s`** (`llama.cpp` `Q4_K_M` baseline) to **`424.5 tok/s`** (`415.9` wall, `380.4` `RUST_1K`, `359.9` `SUSTAINED_2K`) at **`10.70 GiB`** process VRAM (`128K` context) and **`421.7 tok/s`** at **`11.44 GiB`** (`256K` context). Every kept intervention preserves bit-exact `0-diff` greedy parity against non-speculative decoding, and occupied-context needle recall passes `6/6` from **`8K` through `248K`** (`4,412.9 tok/s` prefill, `186.9 tok/s` decode at `248K`).

---

## 1. The Speculative Throughput Equation

Under greedy speculative decoding, output speed factors into two measurable quantities:

$$\text{TPS} = \frac{d_l}{t_{\text{cycle}}}$$

Here $d_l$ is the mean committed tokens per verification step (`1 + accepted_draft_tokens`) and $t_{\text{cycle}}$ is the wall-clock duration of one draft + target verification + state commit cycle. Treating these two terms independently reveals why naive optimizations stall: faster kernels cannot rescue a misaligned drafter, and high acceptance cannot hide host-side synchronization bubbles.

Every measurement in this article follows three invariants:

1. **Committed tokens only:** `temp=0`, `enable_thinking=false`. `decode` reports engine decode throughput; `wall` reports `output_tokens / wall_seconds`.
2. **Live VRAM accounting:** Process VRAM is the `before`/`after` `nvidia-smi` delta in `MiB` and `GiB` (`1 GiB = 1024 MiB`), with no hardcoded desktop subtraction.
3. **Bit-exact parity gate:** Any kernel, graph, or speculative change that diverges from non-speculative target output at `temp=0` is rejected or fixed before benchmarking.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/progression-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/progression-light.svg">
    <img alt="Engineering Progression from 69.5 to 424.5 tok/s" src="../assets/progression-dark.svg" width="920">
  </picture>
</p>

*Figure 1. `CODE_EDIT_1K` decode progression from `69.5` to `424.5 tok/s` across Waves 1C–46 on RTX 5070 Ti 16 GB. Every milestone retains zero host-RAM expert spilling and `0-diff` greedy parity.*

---

## 2. Five Mechanistic Bottlenecks

### 2.1 Why Double Quantization Fails, and Strictly-Downward Allocation Succeeds

At `Q4_K_M`, `Qwen4-35B-A3B` exceeds 16 GB VRAM and forces `-ncmoe 40` host offloading, pinning baseline decode at `69.5 tok/s`. Shrinking the model by requantizing `Q4_K_M` down to `L4-Fast-NVFP4` (Wave 6) lifted speed to `201.9 tok/s` but destroyed `64K` needle recall—quantization noise compounded across the second pass.

Starting instead from BF16-calibrated `GSQ-RCO-IQ2_S` (`12.46 GiB` GPU weights) and quantizing **strictly downward** (`scripts/build_gsq_sub10g_mtp.sh`, `scripts/gsq_sub10g_mtp_types.txt`) preserved recall while cutting `3.12 GiB`:

- **Kept bit-exact:** all dense attention, Gated DeltaNet, shared expert, hyper-connection tensors, `blk.40` Native MTP (`Q4_K`), and 32 already-compact MoE tensors.
- **Quantized downward only:** oversized `IQ3_S` and `IQ2_S` routed expert tensors.

GPU weights shrank from **`12.46 GiB` to `9.34 GiB`**, leaving enough headroom for `128K`–`256K` `int4`/`q4_0` KV cache and DFlash2 drafter weights inside `10.70–11.44 GiB` (or `9.87–9.93 GiB` under strict `<= 10.0 GiB` presets) with `100%` needle recall through `248K`.

### 2.2 Representation Alignment in Speculative Drafting (`hc_mix`)

Initial DFlash2 integration in `llama.cpp` (`qwen4exp.cpp`) stalled at $d_l = 3.06$ (`225.4 tok/s` on `SUSTAINED_2K`). Tracing the hidden-state tap showed a silent feature mismatch:

- Upstream `qwen4exp.cpp` tapped `hc_stream_mean(res_hc)`.
- RadixArk trained DFlash2 on `attn_mix.cur`, the post-hyper-connection read mixture.

Correcting that single tensor tap (Wave 19B) raised $d_l$ from `3.06` to **`4.80–5.31`** (above Basalt's `4.30`) and moved `SUSTAINED_2K` from `225.4` to **`317.0 tok/s` (`+36%`)** with identical weights and FLOPs.

### 2.3 Exposing `1.7 ms/cycle` of Host Overhead in `llama.cpp`

At Wave 21B (`GSQ-RCO-IQ2_S`, $d_l = 5.31$, `328.6 tok/s`), the cycle-time identity yielded $t_{\text{cycle}} = 5.31 / 328.6 = 16.16\text{ ms}$, while GPU kernel execution took `~14.5 ms`. Tracing host calls accounted for the missing `1.66 ms`:

1. **Graph chunking (`GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `-0.57 ms/cycle`):** Default chunking split each verify pass into `16.5` `cudaGraphLaunch` calls. Setting chunk size to `0` collapsed this to `2` launches/cycle.
2. **Synchronous H2D staging (`GGML_CUDA_ASYNC_SET_TENSOR=1`, `-0.83 to -0.90 ms/cycle`):** `set_tensor` issued `39.5` blocking `cudaStreamSynchronize` calls/cycle (`0.901 ms`). A 4 MiB pinned H2D ring buffer + `cudaStreamWaitEvent` cut `set_inp` to `0.206 ms` (`+20 tok/s`).
3. **Host-gather PLE (`splits=1`, `-690 MiB` VRAM):** Keeping Per-Layer Embedding lookup on host gather kept the target step inside a single CUDA graph.
4. **Determinism fix (`mmf.cuh`, `8ed1c60`):** `split_k=4` FP `atomicAdd` on `ssm_beta_alpha` caused silent `temp=0` drift across identical runs. Gating it off restored `0.00000000` max logprob difference across 62 rollbacks and context truncation boundaries.

This brought `llama.cpp` to `352.22` `CODE_EDIT_1K` and **`350.93`** `SUSTAINED_2K` at `128K` (`10.13 GiB`, `14.23 ms/cycle`), and **`347.38`** `SUSTAINED_2K` at `256K` (`10.65 GiB`, `14.88 ms/cycle`).

### 2.4 Sub-Warp MoE Geometry on SM 12.0 (`mmvq.cu`)

Profiling `batch=8` verification (`pp8`) in `ggml-cuda/mmvq.cu` exposed two bandwidth pathologies tied to Qwen4's `K=512` expert width:

- **Half-warp `ffn_down_exps` (`7cdee67`):** Standard 32-lane warps left 50% of lanes idle on `K=512` `IQ1_M`/`IQ2_*` rows. A 16-lane half-warp kernel (`mul_mat_vec_q_moe_halfwarp`) with per-quant `rows_per_block` (`rpb=4` for `IQ1_M`/`IQ2_XXS`/`IQ2_XS`, `rpb=2` for `IQ2_S`) dropped `llama-bench pp8` from `13.76` to **`10.78 ms` (`-27.6%`)** on `Sub10G-MTP` and `14.77` to **`11.19 ms` (`-32.0%`)** on `GSQ-RCO-IQ2_S`.
- **Register-hoisted `y_q8_1` + `LLAMA_HYBRID_COPY=1` (`54998c4`):** Hoisting global `block_q8_1` loads across `gate+up` (`rpb=4`) pushed `CODE_EDIT_1K` to **`360.88 tok/s`** (`14.25 ms/cycle`). Adding 5-gram prompt-copy bypass (`LLAMA_HYBRID_COPY=1`, strict `b=8`) hit **`13.97 ms/cycle`** on `CODE_EDIT_1K` and **`555.49 tok/s`** (`12.87 ms/cycle`) on verbatim `AGENTIC_EDIT`.

### 2.5 Bypassing `ggml_backend_sched`: Zero-`ggml` Mega-Graph & SM 12.0 Tuning (`qwen4_fast_iq`)

Even after optimizing `mmvq.cu`, `llama.cpp` spent `~4 ms/cycle` inside `ggml_backend_sched`. Evaluating [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast) on our `Sub10G-MTP` + `DFlash2 Q8_0` weights removed that scheduler ceiling and exposed two actionable engineering wins (consolidated in [`patches/qwen4_fast_iq1s.patch`](../patches/qwen4_fast_iq1s.patch)):

1. **Fixing the silent `GGML_TYPE_IQ1_S` (type 19) drop (Waves 38–40):** Upstream `DISPATCH_GGML_TYPE` in `kernels_iq_sm86.cuh` omitted `GGML_TYPE_IQ1_S`, causing all six `IQ1_S` MoE tensors (`blk.{1,4,5}.ffn_{gate,up}_exps`) to hit `default: break;` and leave `d_moe_inter_q8` uninitialized (`0/256` parity). Implementing `block_iq1_s`, `dot256_sub8_iq1_s`, and `dequant256_warp32_to_half` restored **`256/256` `0-diff` parity** at **`406.8 tok/s`** (`399.0` wall, `9.72 ms` `DF+Verify` mega-graph).
2. **SM 12.0 MoE geometry, host staging & wave alignment (Wave 42):**
   - Switched `B <= 16` MoE `gate+up` from 4-warp (`128` thr) to 8-warp `k_moe_gu_silu_q8_grouped_v2` (`256` thr).
   - Replaced `rphw=1` `k_moe_down_grouped` (`16,384` CTAs/layer = `655K` CTAs/verify) with multi-row half-warp `k_moe_down_grouped_mr` (`RPHW=4` for `IQ1_M`/`IQ1_S`/`IQ2_XXS`/`IQ2_XS`, `RPHW=2` for `IQ2_S+`, **4x fewer CTAs**).
   - Replaced pageable H2D/D2H step buffers with `cudaHostAlloc` `PinnedStepIO`, vectorized UVA `BF16` `embed_tokens` loads to `uint4` (8x fewer PCIe bursts), aliased verify GDN buffers directly (`-60` D2D memcpy graph nodes, `-11.6 MiB`/step), aligned `lm_parts` from `492` (`6 x 82` RTX 3090) to **`490` (`7 x 70` RTX 5070 Ti)** to eliminate a 2-SM tail wave, fixed overlapping `d_df_taps` D2D copy via `taps_off`, and compiled with `sm_120a --extra-device-vectorization`.

At identical **`10.70 GiB`** VRAM and lower board power (`185.0 W` vs `189.2 W`), `qwen4_fast_iq` reached **`424.5 tok/s` (`415.9` wall)** on `CODE_EDIT_1K`, **`380.4 tok/s` (`376.2` wall)** on `RUST_1K`, and **`359.9 tok/s` (`357.3` wall)** on `SUSTAINED_2K` with **`256/256` `0-diff` parity**.

---

## 3. Engine Comparison & Long-Context Scaling (`8K` to `248K`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-light.svg">
    <img alt="Qwen4-35B-A3B RTX 5070 Ti Engine Comparison" src="../assets/benchmarks-dark.svg" width="920">
  </picture>
</p>

*Figure 2. `CODE_EDIT_1K` and `RUST_1K` decode throughput across `qwen4_fast_iq` (Wave 42), `llama.cpp`, Basalt `v0.7.1`, and Strata `0.1.75.1`. Both `qwen4fast` and `llama.cpp` keep 100% of active weights in VRAM (`0` RAM experts), whereas Basalt spills `8.0 GiB` to host RAM and leaves `205 MiB` VRAM free.*

Scaling context from `128K` to `256K` on `qwen4_fast_iq` (`int4` KV, Wave 46) adds only **`0.74 GiB`** (`10.70 -> 11.44 GiB`), preserves `CODE_EDIT_1K` at **`421.7 tok/s`** (`411.9` wall), and maintains flat prefill speed (`4,412.9 tok/s` at `248K`). By contrast, `llama.cpp` with `LLAMA_KV_RESIDENT=8192` tiering throttles 256K prefill to `~409 tok/s` by `47K` tokens.

| Occupied Depth | Prompt Tokens | Needle | `qwen4_fast_iq` (`int4` KV) | Prefill TPS | Decode TPS | VRAM | Evidence |
|---:|---:|---|---|---:|---:|---:|---|
| `8K` | 8,192 | `SAPPHIRE-7419` | **PASS** | 5,033.6 | 135.0 | 10.70 GiB | `wave45_qwen4_fast_niah_128k.json` |
| `32K` | 32,768 | `COBALT-8832` | **PASS** | 5,055.0 | 200.9 | 10.70 GiB | `wave45_qwen4_fast_niah_128k.json` |
| `64K` | 65,536 | `OBSIDIAN-5194` | **PASS** | 5,029.1 | 225.3 | 10.70 GiB | `wave45_qwen4_fast_niah_128k.json` |
| `96K` | 98,304 | `QUARTZ-3907` | **PASS** | 4,995.4 | 198.5 | 10.70 GiB | `wave45_qwen4_fast_niah_128k.json` |
| `120K` | 122,880 | `BERYL-6482` | **PASS** | 4,995.8 | 224.4 | 10.70 GiB | `wave45_qwen4_fast_niah_128k.json` |
| **`248K`** | **253,952** | **`GARNET-9041`** | **PASS** | **4,412.9** | **186.9** | **11.44 GiB** | `wave46_qwen4_fast_256k.json` |

---

## 4. Falsified Hypotheses & Negative Results

Recording why plausible optimizations fail is as informative as recording what wins. Every entry below was implemented (or audited against GGUF/ISA constraints), measured on the same RTX 5070 Ti, and reverted when it regressed throughput or parity.

| Hypothesis / Experiment | Measured Outcome | Mechanistic Cause |
|---|---|---|
| **`q8_1_reg` hoisting in 8-warp SMEM MoE (`qwen4_fast_iq`, Wave 43)** | `-2.7 tok/s` (`421.8` vs `424.5`), 0-diff pass | Unlike `llama.cpp` (global `y`, 4 warps), `k_moe_gu_silu_q8_grouped_v2` already stages `s_x` in SMEM on 256-thread CTAs; holding `q8_1_reg` live across 4 rows inflates register pressure and reduces SM occupancy |
| **`d_l2_arena` + L2 `Streaming` bypass (`qwen4_fast_iq`, Wave 44)** | Net-flat (`423.7` vs `424.5`, `381.6` vs `380.4` `RUST_1K`) | `missProp=cudaAccessPropertyStreaming` prevents L2 reuse of shared MoE/dense weights across `T=8` tokens, offsetting scratch pinning |
| **Bidirectional `k_df_attn_q8` + `8192` ring (`qwen4_fast_iq`, Wave 41)** | Reverted after GGUF inspection | `dflash2-Qwen4-35B-A3B-Q8_0.gguf` explicitly trains with `dflash.attention.causal = True` and `sliding_window = 2048` |
| **`hybrid-copy` 5-gram bypass on non-verbatim prompts (`qwen4_fast_iq`, Wave 42)** | `-13.5 tok/s` on `CODE_EDIT_1K` (`411.0` vs `424.5`) | False 5-gram matches (`avg_acc=4.544`) trail DFlash2 (`4.755`) unless the prompt contains long verbatim edit spans (kept opt-in via `--mode hybrid-copy`) |
| **`T=10` / `T=12` or shallow-tree verify (`qwen4_fast_iq`, audit)** | Rejected (`+13–32%` est. cycle) | `B > 8` trips the `BT=1 -> BT=2` MMA tile cliff + OOD DFlash2 slots `8..11`; branching breaks linear GDN/PLE/QSA rollback (`+60 MiB`/branch) |
| **`b=12` 2-slot graph + `LLAMA_SUFFIX_EXTEND=1` (`llama.cpp`)** | `-140.8 tok/s` (`56.23 ms/cyc`), parity fail | `b=12 > MMVQ_MAX_BATCH_SIZE (8)` falls back to `F16+cuBLAS` + 35 graph reallocs |
| **`Q8_0` multi-col `MMVQ` fusion (`fusion.cu`)** | `+6.95 ms` `pp8` regression (`10.88 -> 17.83 ms`) | Register spill at `ncols_dst=8` |
| **2-stream `MoE \|\| shexp` (`CONCURRENT_FFN=1`)** | Parity fail, net-flat latency | `ggml_cuda_pool` scratch aliasing across streams |
| **`mmvf.cu` thin F32/BF16 override** | `-0.6 to -2.1 ms/cyc` regression | Slower inside captured CUDA graphs |
| **`ecospec` variable draft buckets (`k=1,3,7`)** | `-114.9 tok/s` (`237.4` vs `352.2`) | CUDA graph bucket thrashing outweighs saved draft compute |
| **`d2t40k` pruned DFlash2 vocab** | `-0.79 d_l` | Lower acceptance than full-vocab `Q8_0`/`Q4_0` |
| **`NVFP4` dense + `blk.40` MTP `q2_K`** | `-29 to -34 tok/s` | `MMVQ_MAX_NVFP4=0` penalized `b=1` MTP; `q2_K` dropped acc `82.5% -> 73.8%` |

---

## 5. Determinism & Parity Receipts

- **`qwen4_fast_iq` (Waves 38–46):** `256/256` exact token match (`0-DIFF PASS`) between `nospec`, `dflash2`, and `hybrid-copy` (`wave42_qwen4_fast_sm120_moe_128k.json`).
- **`llama.cpp` (`8ed1c60` / `54998c4`):** `nospec` (3/3) + host-gather PLE produced 4/4 identical MD5s (`f8f55886f6437bc0ae1ebd7169123087`); DFlash2 Run A vs Run B over 256 tokens (62 rollbacks, `acc=192/434`) achieved `exact_text=True` and `max_lp_diff=0.00000000`; context-boundary shift (`-c 1024`, `prompt_n=518`, `n_pred=506`, `truncated=1`) achieved `exact_match=True`.

---

## 6. Open Frontier

1. **Chasing `500 tok/s` on `qwen4_fast_iq`:** With `q8_1_reg` hoisting (Wave 43) and `Streaming` L2 bypass (Wave 44) falsified, the remaining headroom inside the `11.20 ms` effective `CODE_EDIT_1K` cycle is (a) eliminating dead MoE CTAs (`act_idx >= n_active`) via dynamic work-list dispatch, and (b) overlapping host commit + UVA `embed_tokens` gather with the next draft pass.
2. **Qwen Dec 7 Native MTP update (`e45bb952`):** Qwen published retrained `blk.40.*` Native MTP weights on December 7, 2026 (`+24–27%` reported on 1-layer Native MTP code decode, main weights unchanged). Our primary pipeline uses the 5-layer DFlash2 drafter (`dl = 4.76`), so `blk.40.*` is not on the critical path, though swapping `blk.40.*` into `Sub10G-MTP` would improve Native MTP fallback.

---

## Appendix: Wave 1C–46 Benchmark Ledger

Raw JSON receipts live in [`benchmarks/`](../benchmarks/).

| Wave / Commit | Configuration | Ctx | `RUST_1K` (Wall) | `CODE_EDIT_1K` (Wall) | `SUSTAINED_2K` (Wall) | Process VRAM | Power | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 46** | **`qwen4_fast_iq` 256K** (`Sub10G-MTP`, DFlash2 `Q8_0`, `int4` KV) | **256K** | — | **421.7** (411.9) | — | **11.44 GiB** (`11,717 MiB`) | 189.1 W | **`248K` NIAH PASS** (`4,412.9` pf / `186.9` dec, `wave46_qwen4_fast_256k.json`) |
| Wave 45 | `qwen4_fast_iq` occupied NIAH (`8K`–`120K`, `int4` KV) | 128K | — | — | — | 10.70 GiB (`10,961 MiB`) | — | **`5/5 PASS`**, ~5.0K pf, `224.4` dec @ 120K (`wave45_qwen4_fast_niah_128k.json`) |
| Wave 44 | `qwen4_fast_iq` `d_l2_arena` + L2 `Streaming` bypass (reverted) | 128K | 381.6 (377.3) | 423.7 (414.9) | 359.2 (356.5) | 10.70 GiB (`10,957 MiB`) | 185.0 W | `wave44_qwen4_fast_sm120_l2arena_128k.json` |
| Wave 43 | `qwen4_fast_iq` `q8_1_reg` hoist test (reverted) | 128K | 377.6 (373.4) | 421.8 (413.1) | 358.7 (356.1) | 10.70 GiB (`10,961 MiB`) | 182.8 W | `wave43_qwen4_fast_sm120_reghoist_128k.json` |
| **Wave 42** | **`qwen4_fast_iq` SM 12.0** (`Sub10G-MTP`, 8-warp MoE + `RPHW=4/2`, `PinnedStepIO`, `uint4` UVA, `lm_parts=490`, DFlash2 `Q8_0`) | **128K** | **380.4** (376.2) | **424.5** (415.9) | **359.9** (357.3) | **10.70 GiB** (`10,961 MiB`) | 185.0 W | `wave42_qwen4_fast_sm120_moe_128k.json` |
| Wave 41 | `qwen4_fast_iq` (`PinnedStepIO`, `uint4` UVA, zero-copy GDN, `lm_parts=490`, `sm_120a`, bidir test) | 128K | 369.1 (364.6) | 413.7 (405.3) | 215.2 (214.3) | 10.73 GiB (`10,991 MiB`) | 189.9 W | `wave41_qwen4_fast_sm120_bidir_128k.json` |
| Wave 40 (`94e7d84`) | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, DFlash2 `Q8_0`, `int4` KV) | 128K | 364.0 (360.0) | 406.8 (399.0) | 296.2 (294.4) | 10.70 GiB (`10,961 MiB`) | 189.2 W | `wave40_qwen4_fast_sub10g_dfq8_128k.json` |
| Wave 40 (`94e7d84`) | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, DFlash2 `Q4_0`, strict Sub10G) | 16K | — | 402.3 (393.6) | — | **9.93 GiB** (`10,165 MiB`) | 190.3 W | `wave40` strict Sub10G check |
| Wave 39 | `qwen4_fast_iq` + `IQ1_S` fix (`Sub10G-MTP`, DFlash2 `Q4_0`, `int4` KV) | 128K | 367.4 (363.4) | 401.0 (393.3) | 296.5 (294.7) | 10.58 GiB (`10,839 MiB`) | 192.2 W | `wave39_qwen4_fast_sub10g_128k.json` |
| Wave 38 (`9f8fd46`) | `qwen4_fast_iq` + `IQ1_S` fix (`GSQ-RCO-IQ2_S`, DFlash2 `Q4_0`, `int4` KV) | 128K | 281.2 (278.9) | 398.8 (391.3) | 282.5 (280.7) | 12.84 GiB (`13,151 MiB`) | 196.3 W | `wave38_qwen4_fast_iq2s_128k.json` |
| Wave 37 (`54998c4`) | `llama.cpp` `flagship` (`hw=1`, `rpb=4`, `reg-hoist`, `HYBRID_COPY=0`) | 128K | — | 360.88 (287.82) | 341.61 (320.83) | 10.56 GiB | 172 W | `AGENTIC_EDIT`: 499.73 (`14.25 ms/cyc`) |
| Wave 37 (`54998c4`) | `llama.cpp` `flagship` (`LLAMA_HYBRID_COPY=1`) | 256K | — | 357.28 (293.24) | — | 10.56 GiB | 172 W | `AGENTIC_EDIT`: **555.49** (`12.87 ms/cyc`) |
| Wave 32 (`8ed1c60`) | `llama.cpp` `flagship` (`CHUNK_SIZE=0` + `ASYNC_SET_TENSOR=1`) | 128K | — | 352.22 | 350.93 (328.66) | 10.13 GiB (`10,375 MiB`) | 172 W | `wave32_37_baremetal_audit.json` |
| Wave 32 (`8ed1c60`) | `llama.cpp` `flagship` (`allmmq=1`, `CHUNK_SIZE=0` + `ASYNC_SET_TENSOR=1`) | 256K | — | 312.05 | 347.38 (330.51) | 10.65 GiB (`10,905 MiB`) | 172 W | `wave32_37_baremetal_audit.json` |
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
