# Qwen4-35B-A3B RTX 5070 Ti — Optimization Track Knowledge Base

Markdown-first library of every major inference optimization technique tested across **Waves 1–118** on `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`RTX 5070 Ti 16GB sm_120a` + `Core i7-14700F 12T`, `<= 70%` VRAM, `<= 15 GiB` RAM, `0-DIFF` greedy parity) — recording both **kept wins** and **fail-closed dead ends** so developers and AI agents never waste GPU hours repeating failed experiments.

## Quick Search (SQLite FTS5)

```bash
python3 scripts/techniques_db.py build
python3 scripts/techniques_db.py stats
python3 scripts/techniques_db.py search "paged KV"
python3 scripts/techniques_db.py search "speculative" --verdict rejected --json
```

## Index

| ID | Verdict | Waves | Summary |
| :--- | :--- | :--- | :--- |
| [`hybrid-cpu-gpu-moe-offload`](hybrid-cpu-gpu-moe-offload.md) | **kept** | 1–75 | GDDR7 hot experts + 12T AVX-VNNI cold MoE (`BW_GPU_COLD_PCT=0`, `0-DIFF`) |
| [`idle-slab-prefill-staging-and-mru-cache`](idle-slab-prefill-staging-and-mru-cache.md) | **kept** | 65, 77, 117 | Dual-purpose 332 MiB prefill H2D slab + decode MRU expert cache (`+2.19x` multi-slot prefill) |
| [`dflash2-block-speculative-decoding`](dflash2-block-speculative-decoding.md) | **kept** | 50–109 | Lossless DFlash2 Q4 drafter + `ConfidenceVerifyPolicy {4,6,8}` (`252.3 tok/s` peak) |
| [`async-ple-embed-prefill-and-decode-overlap`](async-ple-embed-prefill-and-decode-overlap.md) | **kept** | 65B, 109, 113 | On-demand embed + double-buffered async PLE prefill (`883 tok/s` @ 131K) |
| [`multislot-cuda-graphs-and-paged-kv`](multislot-cuda-graphs-and-paged-kv.md) | **kept** | 62, 114–115b | 256-tok paged KV + uniform `131K`/`16K` reservation + multi-`B` LRU graphs (`225–248 tok/s`) |
| [`gdn-register-resident-recurrence`](gdn-register-resident-recurrence.md) | **audited** | 1–118 | 512-CTA register-resident `128x128` GDN recurrence vs fused-norm occupancy audit |
| [`rejected-dflash2-soft-kl-distillation`](rejected-dflash2-soft-kl-distillation.md) | **rejected** | 112 | 2M TRC2 + Soft-KL / hard-CE QAT lowered `val_loss` but degraded `E[acc]` |
| [`rejected-tree-spec-and-4width-verify-grid`](rejected-tree-spec-and-4width-verify-grid.md) | **rejected** | 108, 111, 116 | Top-2 tree spec, 4-width `{2,4,6,8}` grid, and in-graph MoE masking (subsumed) |
| [`rejected-host-ram-and-cold-gpu-pct-knobs`](rejected-host-ram-and-cold-gpu-pct-knobs.md) | **rejected** | 90–110 | `BW_GPU_COLD_PCT=20`, `BW_MAPPED_SYNC`, `BW_UVA_HUGEPAGE`, `M==3`, `_MM_HINT_NTA` |
