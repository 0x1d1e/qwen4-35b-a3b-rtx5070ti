# Where the time goes: fitting and accelerating Qwen4 on a 16 GB GPU

*Research snapshot: 8 December 2026, through Wave 46. Measurements from one RTX 5070 Ti. This article distinguishes observed results, interpretations and open hypotheses.*

## The question

A mixture-of-experts model does not execute every parameter on every token. Yet the inactive experts must still be accessible when the router selects them. For Qwen4-35B-A3B, an ordinary quantized checkpoint can exceed the GPU's capacity, forcing expert traffic across the host-device boundary. Even after the experts fit, decoding is constrained by small, irregular matrix operations and by the latency of producing each next token.

We ask whether capacity, representation alignment and execution geometry can be optimized together on one particular machine. The answer so far is encouraging but narrow: **424.5 decode tok/s for one code-edit workload, 359.9 for a 2,048-token workload, and 421.7 for code editing with a 256 Ki-token allocation.** None of those numbers establishes the throughput of a 256 Ki-token *occupied* prompt.

The [measurement receipts](evidence.md) and [reproduction guide](reproduce.md) are part of this article, not optional supplements.

## 1. Three budgets, one autoregressive loop

Think of an inference step as a pipeline with three independent constraints.

```mermaid
flowchart LR
    A[Prompt / committed prefix] --> B[Draft candidate tokens]
    B --> C[Target verifies candidate block]
    C --> D[Commit accepted prefix and correction]
    D --> E[Update KV and recurrent state]
    E --> B
    C -.-> F[Expert weights and GPU kernels]
    E -.-> G[Host staging and synchronization]
```

**Capacity** determines whether the router can reach experts without demand-driven host transfers. **Acceptance** determines how much useful work a verification block commits. **Cycle latency** determines how frequently that work is repeated.

For a run with $N$ verification cycles, let $c_i$ be committed output tokens in cycle $i$, and $t_i$ its elapsed decode time. If the intervals partition measured decoding,

$$
R_{\mathrm{decode}} = \frac{\sum_{i=1}^N c_i}{\sum_{i=1}^N t_i}
= \frac{\overline{c}}{\overline{t}}.
$$

A full-match block, a rejected token, EOS, and a partial final block must be counted using actual committed tokens, not the requested draft length. Drafters are valuable only if the target accepts enough candidates to amortize the additional work. Conversely, improving acceptance alone does not remove synchronization or memory traffic.

The historical llama.cpp receipts report draft length as `dl`; qwen4_fast receipts record `avg_acc`. These fields are retained as recorded: until their definitions and instrumentation are reconciled, do not equate them or derive exact cycle latency from `avg_acc`.

The [machine manifest](../benchmarks/machine-manifest.json) describes 70 SMs, 48 MiB L2, compute capability 12.0, an i7-14700F, approximately 47 GiB system RAM and WSL2 Linux. It records CUDA 12.9 and driver 617.42. These are snapshot metadata, not proof every historical measurement ran with identical clocks or software.

## 2. Capacity: make expert access local

The first route was a smaller target. A Q4_K_M configuration with CPU-resident experts is the historical starting point; its reported 69.48 tok/s code-edit result is not present in the currently linked Wave 1C JSON, so it is not used as a verified speedup denominator.

An NVFP4/Q2K configuration without drafting recorded 138.39 decode tok/s for code editing. A later L4-Fast NVFP4 configuration reached 201.89, but a separate occupied-context probe failed near 64 Ki tokens. Smaller is not automatically better.

| Experiment | Observation | What it establishes |
|---|---|---|
| [Wave 1C](../benchmarks/wave1c_sm120_nvfp4.json), NVFP4/Q2K, no draft | 138.39 decode tok/s | A GPU-resident quantized path can be fast. |
| [Wave 6](../benchmarks/wave6_l4_200_and_sub10g.json), L4-Fast | 201.89 decode tok/s | High speed on a short edit. |
| [Wave 7](../benchmarks/wave7_occupied_niah_256k.json), occupied probe | FAIL at 61,951 prompt tokens | The earlier fast route did not establish long-context recall. |
| [Wave 14](../benchmarks/wave14_verify_sub10g.json), Sub10G-MTP | 3/3 retrieval passes, up to 63,946 prompt tokens | The new route passed these particular probes. |

The next experiment starts from the GSQ-RCO-IQ2_S checkpoint, then selectively requantizes tensors into Sub10G-MTP using the [explicit tensor recipe](../scripts/gsq_sub10g_mtp_types.txt) and [builder](../scripts/build_gsq_sub10g_mtp.sh). The recipe targets routed expert matrices **and** output and token-embedding tensors; untargeted tensors use COPY. It is not a proof that every dense tensor is byte-identical, or that quality relative to BF16 is unchanged. The historical report estimates GPU weights at 9.34 GiB versus 12.46 GiB before this step; a complete tensor-byte/hash manifest is needed to independently establish those footprints.

The current packer replaces the target's embedding tensor with the source GSQ embedding for BF16 UVA access and supplies a separate PLE GGUF. Thus zero expert offload is a placement goal, **not zero host RAM**. Quantization and placement must be evaluated separately.

The likely explanation for the L4 failure is accumulated quantization error; the receipts establish failure, not its unique cause. A matched one-tensor-family ablation would test that mechanism.

## 3. Acceptance: the right hidden state matters

Speculative drafting is a representation-matching problem. DFlash2 predicts candidates using intermediate target activations. If training used one representation and inference supplies another, the target may reject otherwise plausible continuations.

The Qwen4 graph offers two candidates for a hidden-state tap: the mean over hyper-connection streams and the attention read mixture. The current [qwen4exp.cpp](../engines/llama.cpp/src/models/qwen4exp.cpp) uses the latter (`attn_mix.cur`) by default; `LLAMA_QWEN4_DFLASH_MEAN` selects the mean. This is a concrete mechanism, not simply a change in draft depth.

The [Wave 19B receipt](../benchmarks/wave19b_df2_hcmix.json) shows why workload-specific reporting matters:

| DFlash2 configuration | Code edit decode | Code edit dl | Sustained decode | Sustained dl |
|---|---:|---:|---:|---:|
| Q8, FlashHead 32 | 279.17 | 4.16 | 316.97 | 4.80 |
| Q8, no FlashHead | 315.33 | 4.68 | 292.66 | 4.52 |
| Pruned d2t40k | 276.35 | 4.00 | 305.02 | 4.47 |

The best code-edit and sustained numbers come from different configurations. The historical account attributes a large acceptance improvement to the tap correction; the checked-in Wave 19B file does not contain the pre-fix control. A same-prompt, same-weight A/B with both taps would isolate the effect.

Native MTP and FlashHead remain useful alternative paths. [Wave 14](../benchmarks/wave14_sub10g_270tps.json) compares draft depth 3 versus 4 and FlashHead on/off; the faster setting depends on workload. More draft slots are not always better.

## 4. Cycle latency: remove work the GPU should not have to wait for

### The graph is part of the algorithm

At Wave 21B, the GSQ Q8 no-FlashHead sustained run reports 328.58 tok/s and `dl=5.31`. If dl counts committed tokens per cycle, that implies 16.16 ms per cycle. [Wave 32–37's audit](../benchmarks/wave32_37_baremetal_audit.json) reports the following interventions:

- Setting `GGML_CUDA_GRAPH_CHUNK_SIZE=0` reduced launches from 16.5 to 2 per cycle (reported −0.57 ms/cycle).
- A 4 MiB pinned asynchronous H2D ring, enabled by `GGML_CUDA_ASYNC_SET_TENSOR=1`, replaced frequent blocking synchronizations (reported −0.83 to −0.90 ms/cycle).
- Disabling the split-K floating-point atomic accumulation path by default restored repeatability in the measured Gated DeltaNet path. See [mmf.cuh](../engines/llama.cpp/ggml/src/ggml-cuda/mmf.cuh).

The resulting 128 Ki allocated-context llama.cpp run reports 352.22 code-edit and 350.93 sustained decode tok/s. The recorded repeatability check spans 256 tokens and 62 rollbacks. The same audit also reports a 0.0087 log-probability shift between batch-1 and batch-8 accumulation orders; exact tokens are not a blanket bitwise-logit guarantee.

### Map expert rows to the hardware

A 32-lane warp is not inherently the best unit for a short expert matrix row. The [vendored MMVQ kernel](../engines/llama.cpp/ggml/src/ggml-cuda/mmvq.cu) implements a half-warp path and register-hoisted quantized dot products. The intent is to assign fewer lanes per row and reuse activations across output rows. Historical microbenchmarks report improvements, but their full run-level timing receipts are not checked in; treat those detailed kernel deltas as engineering observations, not reproduced measurements.

### Replace the scheduler, then tune the specialized graph

The alternative [qwen4_fast engine patch](../patches/qwen4_fast_iq1s.patch) moves beyond incremental changes to llama.cpp. It specializes the forward and verify path and removes general-purpose graph scheduling from the hot path. The patch implements a missing IQ1_S dispatch and dot/dequantization functions, 256-thread gate/up launches, multi-row half-warp expert-down kernels, pinned step I/O, vectorized embedding loads, GDN buffer reuse, nonoverlapping context taps and 490 lm-head parts (seven waves across 70 SMs).

The missing IQ1_S dispatch was a correctness defect: omitting a quantized tensor type can silently skip expert computation. The [Wave 38 receipt](../benchmarks/wave38_qwen4_fast_iq2s_128k.json) reports exact agreement after the fix for two 256-token tests; it does not independently compare qwen4_fast with llama.cpp or BF16 outputs.

| Same reported target/draft family, 128 Ki allocation | Rust decode | Code edit decode | Sustained decode |
|---|---:|---:|---:|
| [Wave 40](../benchmarks/wave40_qwen4_fast_sub10g_dfq8_128k.json), IQ1_S fix | 364.0 | 406.8 | 296.2 |
| [Wave 41](../benchmarks/wave41_qwen4_fast_sm120_bidir_128k.json), bundled changes + bidirectional/8K draft | 369.1 | 413.7 | 215.2 |
| [Wave 42](../benchmarks/wave42_qwen4_fast_sm120_moe_128k.json), causal 2048 + kernel tuning | 380.4 | 424.5 | 359.9 |

Wave 42 improves over Wave 40 by 4.35% on code edit and 21.5% on sustained generation, at the same reported 10,961 MiB GPU-memory delta. These changes were bundled: the data do not assign a causal fraction of the improvement to each kernel. Wave 41 shows why a shorter edit cannot stand in for sustained decoding.

![Throughput by workload and mode at Wave 42](../assets/workloads.svg)

*Figure 1. Actual Wave 42 decode rates, grouped by workload. DFlash2 wins on these three prompts; hybrid-copy is a conditional optimization for long verbatim spans, not a generally faster default. The source also records wall throughput and power.*

## 5. Context: capacity is not occupancy

Context allocation answers whether the engine reserves enough addressable space. Occupancy answers how much prompt it has actually processed. At long context, prefill, cache movement, recurrent state and draft acceptance can affect throughput differently.

In the current path, doubling the allocation from 131,072 to 262,144 raises the before/after GPU-memory delta from 10,961 to 11,717 MiB (+756 MiB) and reduces the recorded short code-edit decode rate by 0.66%. This is not evidence for flat speed at increasing occupied depth.

![Prefill and short-response decode rates against occupied prompt length](../assets/occupied-context.svg)

*Figure 2. Wave 45 and Wave 46 needle probes; each point is a single recorded case. The final point uses the 256 Ki allocation. The 120 Ki case is explicitly flagged because the stored response is truncated. Prefill and short-response decode have separate scales.*

| Occupied prompt | Prefill tok/s | Decode tok/s | Stored response evidence |
|---:|---:|---:|---|
| 8,192 | 5,033.6 | 135.0 | Exact needle |
| 32,768 | 5,055.0 | 200.9 | Exact needle |
| 65,536 | 5,029.1 | 225.3 | Exact needle |
| 98,304 | 4,995.4 | 198.5 | Exact needle |
| 122,880 | 4,995.8 | 224.4 | PASS flag, truncated output does not show needle |
| 253,952 | 4,412.9 | 186.9 | Exact needle; nine output tokens |

Sources: [Wave 45](../benchmarks/wave45_qwen4_fast_niah_128k.json), [Wave 46](../benchmarks/wave46_qwen4_fast_256k.json). Six PASS flags are reported, five directly supported by stored exact-answer strings. The 248 Ki request took 57.65 seconds overall, with 0.2 rounded wall tok/s. A retrieval response is not a long-generation benchmark.

A meaningful long-context result should pair these occupancy points with fixed 1,024- and 2,048-token generations, uncached prompt verification, multiple needle depths, exact output token counts and repeated wall/engine timing. It should report failures and context overflow, not just successful short responses.

## 6. What did not work

A negative result is useful when it distinguishes two explanations. Here are the most informative cases.

| Intervention | Observed outcome | Interpretation / scope |
|---|---|---|
| [Wave 30](../benchmarks/wave30_bypass_sched.json), scheduler bypass | First divergent token at 103 | Speed gain rejected without parity. |
| [Wave 32–37](../benchmarks/wave32_37_baremetal_audit.json), variable draft buckets | 237.4 vs 352.2 code-edit tok/s | Fixed batch 8 won the reported sweep; graph churn is a plausible explanation. |
| [Wave 41](../benchmarks/wave41_qwen4_fast_sm120_bidir_128k.json), bidirectional/8K draft | Sustained 215.2 vs 359.9 in Wave 42 | Restoring the causal/window configuration coincides with recovery; bundled changes prevent a single-variable inference. |
| [Wave 42](../benchmarks/wave42_qwen4_fast_sm120_moe_128k.json), hybrid-copy | 411.0 vs 424.5 code edit | Repeated prompt substrings alone do not guarantee useful next tokens. |
| [Wave 43](../benchmarks/wave43_qwen4_fast_sm120_reghoist_128k.json), register hoist | 421.8 vs 424.5 code edit | Hoisting that helped llama.cpp did not improve this kernel; register pressure is a candidate mechanism. |
| [Wave 44](../benchmarks/wave44_qwen4_fast_sm120_l2arena_128k.json), persistent L2 arena | 423.7 vs 424.5 code edit; 381.6 vs 380.4 Rust | No clear win without repeated-run variance. |

Other historical experiments (native MTP quantization, draft vocabulary pruning, CUDA quant kernels, speculative depth, KV tiering) remain indexed in the [evidence ledger](evidence.md). Unexecuted proposals, such as larger verification trees and deeper draft slots, are hypotheses rather than measured failures.

## 7. What about other engines?

The aim is not to declare a universal winner. Basalt's [Wave 18 receipt](../benchmarks/wave18_basalt_v071_256k.json) provides wall throughput of 243.46, 322.97 and 346.37 tok/s for Rust, code edit and sustained respectively, with device-wide memory samples. The qwen4_fast Wave 42 wall results are 376.2, 415.9 and 357.3, but at a different allocation, and no complete identical-prompt/model/configuration manifest is present. Strata and the 69.48 tok/s starting point appear in the historical report without complete comparable raw receipts.

A fair engine comparison would hold model weights (or explicitly compare a quality/speed Pareto frontier), tokenizer, prompts, temperature, output limits, occupancy, cache state and power limits fixed. It would separate process memory estimates from whole-device usage and include host RSS, page faults, PCIe traffic and repeated measurements. Until then the numbers are observations, not a ranked leaderboard.

## 8. The remaining frontier

The strongest next experiment is not another isolated peak. It is a fully occupied-context, sustained-generation surface with reproducible quality and hardware measurements.

- **Execution:** instrument committed tokens per cycle and actual draft/verify/commit timings; profile dead expert CTAs and host staging. Test dynamic active-expert dispatch against Wave 42 with parity first.
- **Acceptance:** compare DFlash2 Q8 and Q4, native MTP, and prompt-copy on fixed workloads; record per-cycle accepted lengths and output equivalence. An updated MTP checkpoint must be evaluated independently, not assumed to benefit DFlash2.
- **Capacity:** measure peak GPU delta, host RSS and expert residency at every occupancy. Validate the strict sub-10 GiB alternative separately; do not combine its speed and memory with the flagship.
- **Quality:** run paired quantization and engine baselines on fixed coding, reasoning, structured/tool and retrieval suites. Store full output or token hashes, model/upstream SHA and repeated-run distributions.

At 424.5 tok/s, reaching 500 with unchanged mean committed tokens would require a 15.1% reduction in mean decode time per committed token. That is a quantitative target, not a prediction. The central lesson is simpler: **optimize useful committed work per unit time, under explicit memory and correctness constraints.**

---

[Evidence ledger](evidence.md) · [Reproduce and extend](reproduce.md) · [Raw JSON](../benchmarks/)
