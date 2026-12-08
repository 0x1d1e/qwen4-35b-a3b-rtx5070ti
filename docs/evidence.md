# Evidence ledger

Snapshot: [96938f1a](https://github.com/0x1d1e/qwen4-35b-a3b-rtx5070ti/tree/96938f1a55a9b14c02a2ed0c8245623213ff297c), 8 December 2026. The original narrative and all raw records remain available at that revision. This ledger separates what the checked-in artifacts show from the claims that still need receipts; it does not rewrite raw measurements.

## How to read the numbers

- **Decode**: engine-reported generated tokens per decode interval; **wall**: generated tokens divided by request elapsed time, as recorded. Earlier logs have inconsistent names and may not cover the same boundaries.
- **Allocated context**: maximum context configured for the engine. **Occupied**: actual prompt token count; do not infer it from allocation.
- **GPU-memory delta**: after minus before device memory usage, in MiB; GiB = MiB / 1024. This is an estimate of incremental device memory, not a per-process peak. Device-wide snapshots in older records are not comparable to it without a contemporaneous baseline.
- **Parity**: exact greedy token equality in a stated test, not full-precision quality equivalence, cross-engine equality, or bit-identical logits. Absence of a receipt is not a pass.
- **Workloads**: RUST_1K is 1,024 generated tokens on a Rust task; CODE_EDIT_1K is a 1,024-token code-edit task; SUSTAINED_2K is a 2,048-token generation; AGENTIC_EDIT/long-edit refers to edit-heavy, potentially copyable prompts. The repository does not preserve canonical full prompt hashes for all historical workload runs. CODE_1K is not a separately documented canonical receipt here. Do not equate similarly named workloads across engines without checking prompts.
- A dash means a field is not recorded for the selected run, not zero. Single-run numbers have no reported confidence interval.

## Current measured configurations

Decode and wall tok/s below are shown as decode / wall. Each row comes from a single named record; no best-of-each-column rows.

| Receipt / run | Allocated tokens | Rust | Code edit | Sustained | GPU delta (MiB / GiB) |
|---|---:|---:|---:|---:|---:|
| [W42](../benchmarks/wave42_qwen4_fast_sm120_moe_128k.json), DFlash2 Q8 | 131,072 | 380.4 / 376.2 | 424.5 / 415.9 | 359.9 / 357.3 | 10,961 / 10.70 |
| [W50](../benchmarks/wave50_zero_d2h_overlap_5trial_128k.json), DFlash2 Q8 (5-trial med) | 131,072 | 379.2 / 375.1 | 422.2 / 413.7 | 358.1 / 355.5 | 10,961 / 10.70 |
| [W53](../benchmarks/wave53_sub10g_64k_5trial.json), DFlash2 Q4, `pf=128` (5-trial med) | 65,536 | 382.5 / 378.3 | 420.5 / 412.0 | 349.7 / 347.2 | 10,271 / 10.03 |
| [W51](../benchmarks/wave51_adaptive_spec_5trial_128k.json), `hybrid-copy` (5-trial med) | 131,072 | 372.3 / 368.3 | 410.2 / 402.1 | 353.0 / 350.5 | 10,961 / 10.70 |
| [W54](../benchmarks/wave54_llamacpp_5trial_128k.json), llama.cpp SM120a all-MMQ (5-trial med) | 131,072 | 207.3 / 200.8 | 282.0 / 262.7 | 170.0* / 155.1* | 11,905 / 11.63 |
| W42, hybrid-copy | 131,072 | 374.3 / 370.2 | 411.0 / 402.8 | 353.3 / 350.8 | 10,961 / 10.70 (record-level) |
| [W46](../benchmarks/wave46_qwen4_fast_256k.json), DFlash2 Q8 | 262,144 | — | 421.7 / 411.9 | — | 11,717 / 11.44 |
| [W44](../benchmarks/wave44_qwen4_fast_sm120_l2arena_128k.json), L2 arena | 131,072 | 381.6 / 377.3 | 423.7 / 414.9 | 359.2 / 356.5 | 10,957 / 10.70 |
| [W43](../benchmarks/wave43_qwen4_fast_sm120_reghoist_128k.json), hoist | 131,072 | 377.6 / 373.4 | 421.8 / 413.1 | 358.7 / 356.1 | 10,961 / 10.70 |
| [W41](../benchmarks/wave41_qwen4_fast_sm120_bidir_128k.json), DFlash2 Q8 bidir/8192 | 131,072 | 369.1 / 364.6 | 413.7 / 405.3 | 215.2 / 214.3 | 10,991 / 10.73 |
| [W40](../benchmarks/wave40_qwen4_fast_sub10g_dfq8_128k.json), DFlash2 Q8 | 131,072 | 364.0 / 360.0 | 406.8 / 399.0 | 296.2 / 294.4 | 10,961 / 10.70 |
| [W39](../benchmarks/wave39_qwen4_fast_sub10g_128k.json), DFlash2 Q4 | 131,072 | 367.4 / 363.4 | 401.0 / 393.3 | 296.5 / 294.7 | 10,839 / 10.58 |
| [W38](../benchmarks/wave38_qwen4_fast_iq2s_128k.json), GSQ IQ2_S + Q4 | 131,072* | 281.2 / 278.9 | 398.8 / 391.3 | 282.5 / 280.7 | 13,151 / 12.84 |
| [W32–37](../benchmarks/wave32_37_baremetal_audit.json), llama flagship c128k | 131,072 | — | 352.22 / — | 350.93 / 328.66 | 10,375 / 10.132 |
| W32–37, llama flagship c256k all-MMQ | 262,144 | — | 312.05 / — | 347.38 / 330.51 | 10,905 / 10.649 |
| W32–37, llama flagship c256k MMVQ | 262,144 | 183.77 / — | 344.68 / 301.44 | 321.70 / 302.93 | 10,816 / 10.562 |
| W32–37, llama strict sub10g Q4 | 131,072 | — | 330.33 / 291.38 | 333.43 / 314.49 | 10,103 / 9.866 |
| W32–37, llama quality IQ2_S Q8 | 262,144 | — | 312.22 / 278.63 | 328.58 / 315.95 | 13,832 / 13.508 |
| [W31](../benchmarks/wave31_sub10g_300tps.json), recorded run | — | 158.9 / 148.12 | 248.98 / 229.73 | 219.95 / 213.92 | 10,394 / 10.15 (edit) |

\* W38 context comes from filename/history; the file does not contain an explicit context field. W45 is a separate occupied-context experiment, tabulated in the [report](report.md#5-context-capacity-is-not-occupancy).

The W42 Rust, code-edit and sustained runs record 185.88, 185.04 and 179.2 W respectively. W46 records 189.06 W for code edit. These are recorded GPU power values, not independently integrated energy or system power.

## Experimental archive

A compact index of the checked-in wave receipts. Rates are decode tok/s unless explicitly marked wall. The representative row is not necessarily the best configuration for every workload; read the source for all variants. Allocations and memory fields not recorded in the source are intentionally omitted.

| Wave | Representative observation / experiment | Receipt |
|---|---|---|
| 1C | NVFP4/Q2K no draft: Rust 138.67, edit 138.39; Q4 draft variant edit 160.29 | [JSON](../benchmarks/wave1c_sm120_nvfp4.json) |
| 2 | All-MMQ Q4 drafter: Rust 165.33, edit 176.83 | [JSON](../benchmarks/wave2_sm120_sweep.json) |
| 3A | Graph optimization/vocabulary ablation; graphopt0 edit 162.86 | [JSON](../benchmarks/wave3a_sm120_graphopt.json) |
| 3B | Selective quant kernel dispatch: Rust 158.22, edit 198.82 | [JSON](../benchmarks/wave3b_sm120_prof_and_mmq.json) |
| 4A | MMVF/NVFP4 shape tuning: shape0 edit 175.68 | [JSON](../benchmarks/wave4a_sm120_mmvf_and_shape.json) |
| 5 | L4-Fast + DFlash2 Q4, MMID 4: edit 188.15 | [JSON](../benchmarks/wave5_l4_fast_nvfp4_sub10g.json) |
| 6 | L4-Fast peak edit 201.89; lower-memory variant 138.9 | [JSON](../benchmarks/wave6_l4_200_and_sub10g.json) |
| 7 | Occupied NIAH: pass at 7,800 and 31,010; fail at 61,951 | [JSON](../benchmarks/wave7_occupied_niah_256k.json) |
| 8B | GSQ-RCO IQ2_S MTP2 edit 211.56 | [JSON](../benchmarks/wave8b_gsq_rco_official.json) |
| 9 | Native MTP depth sweep; n=5 edit 230.09 | [JSON](../benchmarks/wave9_mtp_depth_sweep.json) |
| 10 | GSQ/NVFP4 native MTP; n=6 edit 216.24 | [JSON](../benchmarks/wave10_gsq_rco_nvfp4_mtp.json) |
| 10B | MMID ablation; GSQ MMID8 n=5 edit 236.96 | [JSON](../benchmarks/wave10b_mmid_ablation.json) |
| 11 | MTP turbo, n=5 batch spec edit 246.85 | [JSON](../benchmarks/wave11_mtp_turbo.json) |
| 12 | GSQ FlashHead32 n=5 edit 259.76; Sub10G no FH edit 258.93 | [JSON](../benchmarks/wave12_sub10g_flashhead.json) |
| 13 | Sub10G FH32 n=4 edit 268.18 | [JSON](../benchmarks/wave13_fh_and_sub10g.json) |
| 14 | Sub10G n=4 FH32 edit 270.62 | [JSON](../benchmarks/wave14_sub10g_270tps.json) |
| 14 verification | Sustained 225.44; three occupied needle passes | [JSON](../benchmarks/wave14_verify_sub10g.json) |
| 15 | Four core quality probes pass; ncmoe 8/12 memory-speed tradeoff | [JSON](../benchmarks/wave15_strict_sub10g.json) |
| 16 | Basalt reference edit 215.98 wall | [JSON](../benchmarks/wave16_basalt_v071.json) |
| 16B | All-MMQ Sub10G MTP n=5 edit 267.34 | [JSON](../benchmarks/wave16b_allmmq_sub10g.json) |
| 17 | ncmoe2 strict edit 226.15; 63,946-token retrieval pass | [JSON](../benchmarks/wave17_strict_nc2_sub10g.json) |
| 18 | Basalt 256K reference: edit 322.97 and sustained 346.37 wall; context from filename | [JSON](../benchmarks/wave18_basalt_v071_256k.json) |
| 19B | hc_mix + DFlash2 Q8 no FH: edit 315.33; FH32: sustained 316.97 | [JSON](../benchmarks/wave19b_df2_hcmix.json) |
| 20 | GSQ all-MMQ Q8: edit 310.58, sustained 309.98 | [JSON](../benchmarks/wave20_df2_350tps_push.json) |
| 21A | Draft vocabulary caps; full edit 301.96, 32K cap 242.99 | [JSON](../benchmarks/wave21a_df2_vocab.json) |
| 21B | Warmed GSQ Q8 no FH: sustained 328.58, dl 5.31; edit 284.81 | [JSON](../benchmarks/wave21b_ram_warmed.json) |
| 22 | Thread/poll sweep; GSQ t1 sustained 312.49 | [JSON](../benchmarks/wave22_t1_poll100.json) |
| 23 | No-tier 256K GPU embedding edit 301.43; sustained 246.03 | [JSON](../benchmarks/wave23_notier_256k.json) |
| 24 | Single split Sub10G DFlash2 edit 303.23 | [JSON](../benchmarks/wave24_splits1.json) |
| 25 | NVFP4 DFlash2 edit 281.26 | [JSON](../benchmarks/wave25_nvfp4_df2.json) |
| 26 | Sibling-engine sync: p2/nc3/l2a edit 200.58 | [JSON](../benchmarks/wave26_sync_3050.json) |
| 28 | MMVQ8 sweep: GSQ edit 278.36, sustained 281.14 | [JSON](../benchmarks/wave28_mmvq8_sweep.json) |
| 29 | Fast replay: GSQ edit 279.9, sustained 286.04 | [JSON](../benchmarks/wave29_fastreplay.json) |
| 30 | Scheduler bypass first parity divergence at token 103 | [JSON](../benchmarks/wave30_bypass_sched.json) |
| 31 | Recorded Sub10G run edit 248.98, 10.15 GiB delta | [JSON](../benchmarks/wave31_sub10g_300tps.json) |
| 32–37 | Determinism, graph launch, async transfer and flagship/strict variants | [JSON](../benchmarks/wave32_37_baremetal_audit.json) |
| 38 | qwen4_fast IQ1_S correction, GSQ IQ2_S + Q4 | [JSON](../benchmarks/wave38_qwen4_fast_iq2s_128k.json) |
| 39 | Sub10G + Q4 | [JSON](../benchmarks/wave39_qwen4_fast_sub10g_128k.json) |
| 40 | Sub10G + Q8 | [JSON](../benchmarks/wave40_qwen4_fast_sub10g_dfq8_128k.json) |
| 41 | SM12 staging/alignment and bidirectional draft | [JSON](../benchmarks/wave41_qwen4_fast_sm120_bidir_128k.json) |
| 42 | Current flagship, modes and parity | [JSON](../benchmarks/wave42_qwen4_fast_sm120_moe_128k.json) |
| 43 | Register hoist/L2 limit | [JSON](../benchmarks/wave43_qwen4_fast_sm120_reghoist_128k.json) |
| 44 | Persistent L2 arena | [JSON](../benchmarks/wave44_qwen4_fast_sm120_l2arena_128k.json) |
| 45 | Occupied 8–120 Ki retrieval | [JSON](../benchmarks/wave45_qwen4_fast_niah_128k.json) |
| 46 | 256 Ki allocation and 248 Ki occupied retrieval | [JSON](../benchmarks/wave46_qwen4_fast_256k.json) |
| 47 | Reproducibility manifest, 5-trial median/IQR baseline (`422.8` edit / `378.1` rust / `358.1` 2K, `IQR <= 0.6`), `O(1)` `serve.py` decoder, and `10/10` quality check (`488.4` HTTP wall on coding) | [Manifest](../benchmarks/reproducibility-manifest.json) · [5-Trial](../benchmarks/wave47_baseline_5trial_128k.json) · [Quality](../benchmarks/wave47_quality_check.json) |
| 49 | 1D flattened persistent-CTA MoE (`280` GU / `560` Down on 70 SMs): `-10.0` edit / `-12.0` rust / `-7.9` 2K across 5 trials (0-diff pass, reverted to Wave 42 due to heterogeneous expert tail imbalance + inter-tile `__syncthreads()`) | [JSON](../benchmarks/wave49_persistent_moe_5trial_128k.json) |
| 48 | Occupied-context sustained 1,024-token generation (`262,144` `int4` KV, `11.44 GiB`, 3 trials/depth): `8K` `258.7` (`13.22 ms/cyc`), `64K` `214.5` (`13.33 ms/cyc`), `128K` `195.6` (`13.50 ms/cyc`), `192K` `223.2` (`13.62 ms/cyc`), `248K` (`254,976` occ) `278.1` (`13.84 ms/cyc`, `pf 4,414 tok/s`, `TTFT 57.6 s`) | [JSON](../benchmarks/wave48_occupied_sustained_256k.json) |
| 50 | Zero-D2H `cudaHostAllocMapped` GPU accept (`k_df_pack_step_res`) + contiguous 16 B `StepIn` + `reset_state()` pre-warmup UB fix (kept): `+1.1` `RUST_1K` (`379.2`), `-0.5 ms` TTFT, `5.6x` lower `SUSTAINED_2K` jitter (`stdev 0.26`), `256/256` 0-diff | [JSON](../benchmarks/wave50_zero_d2h_overlap_5trial_128k.json) |
| 51 | Adaptive speculation (`dflash2` vs `hybrid-copy` `>=8-gram`, 5 trials/mode, `256/256` 0-diff `2be9d4f8015a0c71`): `hybrid-copy` reaches `657.4` dec / `570.8` wall (`10.09 ms/cyc`) on `verbatim_edit_1k` (`+53.7` over `dflash2`'s `603.7`), while paying `-6.0` / `-12.6` / `-5.8` on non-verbatim prompts | [JSON](../benchmarks/wave51_adaptive_spec_5trial_128k.json) |
| 52 | Blackwell `sm_120a` kernel/register/bandwidth audit (`651` compiled kernels, `19` with spills): `--profile-step` measures `T=1` `6.967 ms`, `T=8` verify `7.253 ms` (`+4.1%` for 8x tokens), `DFlash2` `1.276 ms`, `DF+Verify` `9.378 ms`, `commit(5)` `0.472 ms`; eliminating `k_moe_down_grouped_mr` spills via `__launch_bounds__(128, 3)` (`168` regs, `25%` occupancy) improved `T=1` (`6.616 ms`) but regressed `T=8` (`372.8` rust / `416.0` edit / `353.8` 2K) and was rejected in favor of `33%` occupancy (`128` regs) | [JSON](../benchmarks/wave52_sm120a_audit.json) |
| 53 | Sub-10 GiB frontier without host expert spill (`10,240/10,240` VRAM experts, `DFlash2 Q4_0`, `64K` `int4` KV): `10,271 MiB` (`10.030 GiB`) at `pf=128` (`382.5` `RUST_1K`, `420.5` `CODE_EDIT_1K`, `256/256` 0-diff); `10,243 MiB` (`10.003 GiB`) at `pf=64`; `<64K` (`48K`/`32K`) rejected due to upstream `B<64` prefill/acc regression | [JSON](../benchmarks/wave53_sub10g_64k_5trial.json) |
| 54 | Controlled 5-trial engine comparison (`llama.cpp` SM120a all-MMQ vs `qwen4_fast_iq` W50, identical `Sub10G-MTP` + `DFlash2 Q8_0`, `128K`): `qwen4_fast_iq` leads `1.83x` on `rust_1k` (`379.2` vs `207.3`), `1.50x` on `code_edit_1k` (`422.2` vs `282.0`), `4.6-5.1x` lower TTFT, and `-944 MiB` VRAM (`10.70` vs `11.63 GiB`) | [JSON](../benchmarks/wave54_llamacpp_5trial_128k.json) |
| Pi trace | Production `pi` coding-agent streaming session (`131,072` context, `32,768` max_tokens, `./scripts/launch.sh`): peaked at `490.9 tok/s` decode (`6.65x` accept, `4,695 tok/s` prefill) on a `19,002`-prompt / `32,768`-completion turn and sustained `4,561–4,699 tok/s` prefill and `282.9–362.0 tok/s` decode across `50+` turns up to `88,988` occupied tokens | User server log (Dec 8) |
| 53 | Sub-10 GiB frontier without host expert spill (`10,240/10,240` VRAM experts, `DFlash2 Q4_0`, `64K` `int4` KV): `10,271 MiB` (`10.030 GiB`) at `pf=128` (`382.5` `RUST_1K`, `420.5` `CODE_EDIT_1K`, `256/256` 0-diff); `10,243 MiB` (`10.003 GiB`) at `pf=64`; `<64K` (`48K`/`32K`) rejected due to upstream `B<64` prefill/acc regression | [JSON](../benchmarks/wave53_sub10g_64k_5trial.json) |

Additional records: [L4 quantization plan](../benchmarks/l4_lightcone_quant_plan.json) is an analyzer output/projection rather than measured accuracy; [quality prompts](../benchmarks/quality/prompts.json) are test inputs rather than results; [machine manifest](../benchmarks/machine-manifest.json) is a host snapshot. The repository has no separate Wave 27 receipt or individual Wave 33–37 JSONs in this snapshot.

## Claim audit and limitations

| Claim | Status at this snapshot |
|---|---|
| W42/W46 headline and memory deltas | Directly recorded. Occupancy not supplied for headline code-edit runs. |
| W45/W46 6/6 NIAH | Six PASS flags; five stored answers directly verify the needle. 120 Ki output is truncated. |
| W42 exact greedy parity | Reported for 256 tokens against same-engine no-spec; full token vectors/hashes absent. |
| W46 exact parity at 248 Ki | Retrieval receipt only; separate long-context no-spec parity not recorded. |
| No host expert spill | Intended resident placement in setup/patch; no complete per-run expert/PCIe telemetry for flagship. Host embedding/PLE memory remains. |
| Strict sub-10 GiB | W32–37 9.866 GiB measured delta; historical 9.93 GiB qwen4_fast 16K result lacks an individual raw receipt. Different configuration from flagship. |
| W31 330.33 edit / 333.43 sustained | Misattributed in the historical table: these appear in W32–37 strict configuration, not W31. |
| W19B single 315.33 edit / 316.97 sustained run | Invalid combination: no-FH and FH32 variants, respectively. |
| W21B 312.22 edit | W21B GSQ no-FH shows 284.81; 312.22 belongs to W32–37 quality configuration. |
| 69.48 baseline and 6.11x speedup | Historical narrative only; linked W1C JSON lacks the no-draft Q4_K_M baseline. Different quantization and placement also prevent an engine-only attribution. |
| W37 360.88 edit / 555.49 agentic edit | Historical narrative; W32–37 JSON does not include those exact runs. Preserve as unverified historical observations. |
| Basalt 348.20 decode / 8 GiB RAM | Historical narrative only; W18 stores wall TPS and device-wide GPU strings, not decode or host RAM. |
| Strata 140.30 decode / 105.90 wall | Historical narrative only; no standalone raw receipt in this snapshot. |
| Full BF16 quality preservation | Not established by small needle tests or same-target parity. |
| Cycle-level attribution and earlier exact microbenchmark deltas | Some are summarized in W32–37 or prior prose, not accompanied by full profiling traces. |

Historical observations and hypotheses not promoted to measured claims are retained in the [original Wave 1C–46 narrative at the pinned revision](https://github.com/0x1d1e/qwen4-35b-a3b-rtx5070ti/blob/96938f1a55a9b14c02a2ed0c8245623213ff297c/docs/report.md). This includes detailed half-warp timings, the reported AGENTIC_EDIT peak, 16K strict preset, external engine comparisons, and the native MTP update discussion.

## Evidence required for the next wave

Record repo and upstream commit, checkpoint and tokenizer SHA-256, exact prompt or hash plus actual prompt count, template, generation parameters, output count/hash, allocation, cache condition, engine timing and wall timing, parity reference, hardware telemetry, failure reasons and repeated-run dispersion. Keep original records immutable; corrections belong in a new receipt with an explicit reference to the superseded claim.

Use the [reproduction guide](reproduce.md) for the scripts and compatibility boundaries.
