# Benchmark & Hard-Cap Verification Protocol

Every claim in this repository is governed by a fail-closed measurement contract.

## 1. Permanent Hardware Hard Caps

| Metric | Hard Ceiling | Verification Method |
| :--- | :---: | :--- |
| **Global NVML VRAM** | `≤ 70.0%` (`11,412 MiB` / `11.14 GiB` of `16,303 MiB`) | Background `nvidia-smi --query-gpu=utilization.gpu,memory.used` polling at `50–100 ms`. Zero samples = **FAIL**. |
| **Mean Active GPU Util** | `≤ 70.0%` | Mean of active (`util > 0`) `nvidia-smi` samples during decode. |
| **Host RAM** | `≤ 15.0 GiB` (`15,360 MiB`) | Process-tree RSS + OS page-cache delta (`O_DIRECT` keeps delta near zero). |
| **CPU Threads** | `≤ 12` physical cores (`8P + 4E`) | Sysfs topology discovery + `pthread_getaffinity_np` pinning. |
| **Parity** | `0-DIFF` (`100%` exact token match) | Greedy decoding (`temperature=0, top_k=1`) vs reference / `nospec`. |

> **WSL2 NVML Note:** Under Windows/WSL2 WDDM, `cudaMemGetInfo` over-reports allocation by `~1,040 MiB` relative to global `nvidia-smi`. `zako-lamq`'s default `--vram-target-mib 12000` lands at **`10,960 MiB` (`67.23%`)** real NVML VRAM.

## 2. Running the Suites

```bash
# Cyber Q4_K_M Protocol v2.1 (n=3 coding, editing, tool-calling, 0-DIFF release gate)
python3 scripts/bench_protocol_v2.py

# Unified zako direct CLI smoke (LAMQ 262K + Cyber 131K)
./engines/zako/zako --model models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB --max-tokens 256
BW_VRAM_CAP_MB=11412 BW_CPU_THREADS=12 ./engines/zako/zako \
  --model models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq --mode both --max-tokens 64
```
