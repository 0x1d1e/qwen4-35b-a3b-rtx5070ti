# Fitting a 30.6 GiB MoE Model Inside 11.1 GiB VRAM at 215 tok/s

`Qwen4-35B-A3B-Cyber-Q4_K_M` is a 35B-parameter sparse MoE model (40 layers, 256 routed experts per layer, top-8 active) totaling **30.62 GiB** on disk. Running it on a single 16 GB RTX 5070 Ti under Windows/WSL2 while reserving 30% of VRAM and >30 GiB of host RAM for desktop apps imposes a three-way budget:

- **VRAM <= 11.14 GiB** (`11,412 MiB` global including WDDM overhead)
- **Host RAM <= 15.0 GiB** (`15,360 MiB` process tree + OS page-cache delta)
- **CPU <= 12 cores** on an Intel Core i7-14700F (`8P + 12E`)

At Wave 66—our first run satisfying all three caps at 0-DIFF greedy parity—`RUST_1K` decoded at `61.3 tok/s` and `VERBATIM_EDIT` at `116.0 tok/s`. By Wave 101 (`89dfd99`), those same workloads reach **94.5 tok/s** (`110.5` peak) and **197.4 tok/s** (`215.3` peak), with `CODE_1K` stepping at **38.4 verify steps/sec** (`26.0 ms/step`)—all without lowering quantization, breaking 0-DIFF parity, or exceeding any cap.

This report documents *why* each bottleneck dominated when it did, the exact mechanism that removed it, and the ideas that failed.

---

## 1. Where the 30.62 GiB Lives

A naive split puts layers on GPU and spills whole layers to CPU. That wastes GDDR7 bandwidth on rarely routed experts and forces dense attention/GDN projections over PCIe. Instead, we partition by tensor access frequency:

```text
30.62 GiB Q4_K_M Weights + KV + Drafter
├── GDDR7 VRAM (11.10 GiB peak / 69.7% global)
│   ├── Dense Attn / GDN / Shared Experts / lm_head   2.50 GiB  (100% resident, INT8-TC packed)
│   ├── INT4 KV Cache (131,072 ctx, 10 QSA layers)    0.68 GiB  (100% resident)
│   ├── DFlash2 Speculative Drafter (Q4_0)            0.40 GiB  (100% resident)
│   ├── Hot Routed Experts + Idle Prefill Slab Cache ~6.90 GiB  (online decaying-LFU)
│   └── Per-layer CUDA Graphs + WDDM overhead        ~0.62 GiB
├── Host DDR5 RAM (13.26 GiB peak / 15.0 GiB cap)
│   └── Cold Routed Experts (Q4_K)                  ~10.0 GiB   (executed in-place on 12T AVX-VNNI)
└── NVMe SSD via O_DIRECT (0.1 MiB page-cache delta)
    ├── Per-Layer Token Embeddings (PLE, IQ4_NL)     10.73 GiB  (20 MiB lock-free hot cache)
    └── Token Embeddings (BF16)                       0.95 GiB  (16 MiB lock-free hot cache)
```

Two properties make this split fast:

1. **PLE and token embeddings are sparse row lookups.** Reading only the active token rows via 12-thread `O_DIRECT` `pread()` cuts host RAM by `11.68 GiB` (`26.05 -> 13.26 GiB`) while adding `< 0.1 MiB` of OS page-cache pressure.
2. **Cold MoE experts never cross PCIe as weights.** A single `Q4_K` expert weighs `1.69 MiB`; the quantized activation vector for one token weighs `2.0 KiB`. Computing cold experts in DDR5 on AVX-VNNI and exchanging only activations reduces PCIe traffic by >180×.

---

## 2. Anatomy of One Speculative Verify Step

DFlash2 drafts `T` candidate tokens per step (`T ∈ {4, 6, 8}` chosen dynamically by draft confidence). Every layer executes hot and cold experts concurrently:

```text
[GPU Stream: Blackwell sm_120a]                    [CPU Pool: 8P + 4E AVX-VNNI]
   │                                                  │
   ├─ g_l_pre[b][l] (CUDA Graph)                      │  (spinning hot, 0 OS wakeups)
   │   ├─ Attention / GDN + Router                    │
   │   └─ k_mirror_cold_d2h ──(zero-copy D2H)────────▶├─ Dynamic 32-row GU tile steal
   │                                                  │   └─ Last tile runs parallel AVX2 Q8 quant
   ├─ g_l_moe[b][l] (CUDA Graph)                      ├─ In-place spin barrier (no second wake)
   │   ├─ Hot Experts (GDDR7 INT8-TC)                 ├─ Dynamic 64-pair DN tile steal
   │   └─ (overlapped with CPU cold MoE)              │   ├─ M==1: 4-row zero-spill AVX-VNNI
   │                                                  │   └─ M==2: 2-row zero-spill AVX-VNNI
   ├─ k_hc_combine_cvec_norm_q8 ◀─(zero-copy H2D)─────┴─ AVX2 deterministic per-token reduction
   │   (fuses cold sum via 64-bit slot bitmask)
```

---

## 3. Three Bottleneck Regimes (Waves 66 → 101)

Profiling every layer (`BW_PROFILE_LAYERS=1`) revealed three distinct regimes. Optimizing the wrong regime barely moved wall-clock speed; removing the active bottleneck jumped throughput by 10–43% per wave.

| Wave | Commit | Mechanism | `RUST_1K` | `CODE_1K` | `CODE_EDIT_1K` | `VERBATIM_EDIT` | `TOOL` | `SUST_16K` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 66 | `wave66` | 0-DIFF parity + `O_DIRECT` PLE | 61.3 | 71.4 | — | 116.0 | 55.4 | — |
| 91 | `532b006` | `10850 MiB` cap + 131K sweep | 69.9 | 73.5 | 86.1 | 136.2 | 62.9 | 65.8 |
| 95 | `31dd80d` | Hot P-core spin + AVX2 Q8 quant | 67.1 | 77.3 | 71.0 | 133.8 | 71.8 | 66.7 |
| 97 | `050293c` | Zero-copy `cudaHostAllocMapped` D2H/H2D | 73.3 | 82.8 | 93.5 | 143.7 | 74.6 | 82.0 |
| 98 | `2be8f38` | AVX2 per-token reduce fused into combine | 75.1 | 79.8 | 90.6 | 150.4 | 73.3 | 72.4 |
| 99 | `2c6a31a` | Per-layer CUDA graphs (`B=1,8`) + `8P+4E` | 78.9 | 93.3 | 107.4 | 182.1 | 83.8 | 78.2 |
| 100 | `9d9ba92` | Dynamic tile steal + fused barrier + `M==2` | 85.5 | 104.7 | 101.3 | 178.3 (`206.2` pk) | 88.5 | 94.9 |
| **101** | **`89dfd99`** | **Graphs for all `B={1,4,6,8}` + 4-row `M==1`** | **94.5** | **117.1** | **145.3** | **197.4 (`215.3` pk)** | **102.7** | **96.3** |

*All numbers are median decode tok/s (`n=3` on 1K suites, `n=1` on `TOOL` and `SUST_16K`). Peak values shown where relevant.*

### Regime A: Host-Device Synchronization & Copy Overhead (Waves 94–98)
On WSL2 WDDM, small synchronous copies and scatter kernels stall the command queue.
- **Zero-copy mapped host buffers (Waves 96–97)**: Moving `h_cold_packed` and cold activation mirrors to `cudaHostAllocMapped` eliminated 80 explicit `cudaMemcpyAsync` calls per step.
- **CPU-side deterministic reduction (Wave 98)**: Cold experts used to scatter partial `[B, 8, 2048]` buffers to GPU (`k_scatter_cold_part8`). Reducing cold slots per token in ascending slot order on AVX2—and passing a 64-bit cold slot bitmask to `k_hc_combine_cvec_norm_q8`—deleted 40 kernel launches/step, cut PCIe cold H2D volume by **4.4×** (`2.18 -> 0.05 ms`), and preserved bit-exact FP32 accumulation order.

### Regime B: The WSL2 WDDM Launch Tax (Waves 99 & 101)
On-demand `O_DIRECT` PLE reads happen on the CPU between layers, which prevents capturing the entire 40-layer forward pass into a single CUDA Graph. Without graphs, each decode step submitted ~1,040 eager WDDM kernel launches.
- **Per-layer graph splitting (Wave 99)**: Splitting each layer into two reusable graphs (`g_l_pre` before the CPU cold handoff and `g_l_moe` during CPU cold execution) removed ~920 WDDM launches/step for only `+24 MiB` VRAM.
- **Closing the adaptive-`T` graph hole (Wave 101)**: Wave 99 only captured `B=1` and `B=8`. Profiling showed adaptive speculation (`T ∈ {4, 5, 6, 8}`) spent **50–70% of steps** at `T=4, 5, 6`, silently falling back to eager WDDM launches. Restricting `T_GRID = {4, 6, 8}` and capturing per-layer graphs for all `B ∈ {1, 4, 6, 8}` (`+20 MiB` VRAM) produced the single largest jump across non-verbatim workloads: `CODE_EDIT_1K` **+43.4%**, `TOOL_CALLING` **+16.0%**, `CODE_1K` **+11.8%**, `RUST_1K` **+10.5%**.

### Regime C: Heterogeneous Core Stragglers & Register Pressure (Waves 99–101)
Microbenchmarking 12-thread DDR5 streaming read bandwidth on the i7-14700F exposed a surprising hardware constraint:
- `8P + 4SMT` (hyperthreads on P-cores): **61.09 GB/s**
- `8P + 4E` (12 physical cores): **69.00 GB/s** (+12.9%)
- `8P` only: **73.86 GB/s** (higher per-core BW, but lower AVX-VNNI ALU throughput)

Switching `PCORE_MAP[12]` to `8P + 4E` (`{0,2,4,6,8,10,12,14,16,17,18,19}`) raised DDR5 bandwidth, but exposed a new bottleneck: **static equal row chunking stalled 8 fast P-cores waiting for 4 slower E-cores at 80 barriers/step.**

- **Dynamic work-stealing + fused barrier (Wave 100)**: Replaced static chunking with lock-free atomic tile stealing (32-row Gate/Up tiles, 64-pair Down tiles). The last thread finishing a token's Gate/Up tiles runs `quantize_f32_512_to_q8` inline, then all 12 threads sync on a single in-place spin counter before stealing Down tiles—eliminating 40 thread-pool wakeups/step and letting P-cores absorb ~2× the work of E-cores automatically.
- **Zero-spill AVX-VNNI microkernels (Waves 99–101)**: Added register-resident fast paths for `M==1` (4-row unrolled Down projection, `cpu_dot_q4k_4rows_m1`) and `M==2` (2-row unrolled), cutting stack spills and halving activation reloads from L1.

---

## 4. Negative Results & Dead Ends

Four plausible optimizations failed verification and were reverted:

1. **Zero-syscall GPU→CPU spin flag (`h_cold_sync_flag` + `__threadfence_system()`, Wave 98)**: Attempted to replace `cudaEventQuery` with a pinned host flag written by the GPU. Under WSL2 WDDM, host-visible coherence lagged the flag write, failing greedy parity at token 1 (`1/128 DIFF`) for `< 0.3 ms` potential gain. Reverted immediately.
2. **GPU Cold Expert Offload (`BW_GPU_COLD_PCT=25`, Wave 100)**: Moving 25% of cold experts onto GPU execution diverged at token 4 (`RUST_1K 4/256`, `TOOL_CALLING 7/324`) due to FP32 reduction-order differences between CUDA and AVX-VNNI. Permanently locked `BW_GPU_COLD_PCT=0`.
3. **Disabling Adaptive Speculation (`BW_ADAPTIVE_SPEC=0`, Wave 101)**: Tested fixing `T=4` to keep graph count minimal. `VERBATIM_EDIT` collapsed from `178.3` to `112.8 tok/s` (`acc 7.51 -> 3.98`). Led directly to capturing graphs for all `B ∈ {1, 4, 6, 8}` instead.
4. **Aggressive Staging Promotion (`stage_promo_q<512, promo=32`, Wave 93)**: Increased cold-to-hot churn without improving hit rate; reverted to `q<64, promo=24`.
