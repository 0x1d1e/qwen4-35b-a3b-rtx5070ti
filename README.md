# qwen4-35b-a3b-rtx5070ti

Serving **Qwen4-35B-A3B** on a single **RTX 5070 Ti 16 GB** (`sm_120a`) with zero host-RAM expert spilling and bit-exact greedy parity (`temp=0`): **`424.5 tok/s`** at `128K` (`10.70 GiB` VRAM) and **`421.7 tok/s`** at `256K` (`11.44 GiB` VRAM, `248K` NIAH PASS), up from `69.5 tok/s` baseline.

## Quick Start

```bash
# 1. Setup & compile patched qwen4_fast_iq (sm_120a) + pack weights
./scripts/setup_qwen4_fast.sh

# 2. Serve OpenAI-compatible API on http://127.0.0.1:8080/v1
./scripts/launch.sh                  # 128K ctx (10.70 GiB)
MAX_SEQ=262144 ./scripts/launch.sh   # 256K ctx (11.44 GiB)
```

## Links

- **Technical report, charts & Wave 1C–46 ledger:** [`docs/report.md`](docs/report.md)
- **Raw benchmark JSONs:** [`benchmarks/`](benchmarks/)
- **Upstreams:** [LazyGreed/qwen4-35b-a3b-rtx3050](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) (`80938ab`) · [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) ([`patches/qwen4_fast_iq1s.patch`](patches/qwen4_fast_iq1s.patch))
