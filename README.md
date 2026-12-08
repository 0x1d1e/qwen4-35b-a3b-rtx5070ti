# Qwen4-35B-A3B on one RTX 5070 Ti

**How much useful generation can a 35B hybrid MoE deliver on a single 16 GB GPU?** This is a hardware-specific inference research project, not a general-purpose engine or a leaderboard.

The current path combines a mixed-bit target, DFlash2 drafting and a patched [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) runtime specialized for Blackwell SM 12.0.

| Allocated context | Workload | Decode tok/s | Wall tok/s | GPU-memory delta |
|---:|---|---:|---:|---:|
| 128 Ki tokens | Code edit, 1,024 output tokens | 424.5 | 415.9 | 10.70 GiB |
| 128 Ki tokens | Rust, 1,024 output tokens | 380.4 | 376.2 | 10.70 GiB |
| 128 Ki tokens | Sustained, 2,048 output tokens | 359.9 | 357.3 | 10.70 GiB |
| 256 Ki tokens | Code edit, 1,024 output tokens | 421.7 | 411.9 | 11.44 GiB |

Sources: [Wave 42](benchmarks/wave42_qwen4_fast_sm120_moe_128k.json), [Wave 46](benchmarks/wave46_qwen4_fast_256k.json). Allocated context is not prompt occupancy. At 248 Ki occupied prompt tokens, a separate nine-token needle-retrieval response reports 186.9 decode tok/s and 4,412.9 prefill tok/s; sustained long-context code throughput remains unmeasured in these receipts. Expert weights are intended to reside on GPU; embeddings and PLE still use host memory. Wave 42 reports exact greedy token agreement over a 256-token check, not universal numerical or full-precision equivalence.

![Wave 42 throughput by workload and draft mode](assets/workloads.svg)

## Run

With the required GGUFs and Python/CUDA dependencies already installed:

```bash
export QWEN4_ROOT="$PWD"
./scripts/setup_qwen4_fast.sh
./scripts/launch.sh                  # 131072 allocated tokens
MAX_SEQ=262144 ./scripts/launch.sh    # 262144 allocated tokens
```

The local API listens at `http://127.0.0.1:8080/v1`. Setup is not a complete cold-install recipe; see [required files, build limitations and verification](docs/reproduce.md) before running it.

## Read the research

- [Technical report: where the time goes](docs/report.md) — mechanisms, interventions, negative results and open questions.
- [Evidence ledger](docs/evidence.md) — raw receipts, historical results and claim boundaries.
- [Reproduction guide](docs/reproduce.md) — environment, setup, measurement, engine and tool map.

[Raw benchmarks](benchmarks/) · [Machine manifest](benchmarks/machine-manifest.json) · [Engine patch](patches/qwen4_fast_iq1s.patch) · [RTX 3050 sibling research](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050)

Licensed under [MIT](LICENSE); external models and upstream software retain their own terms.
