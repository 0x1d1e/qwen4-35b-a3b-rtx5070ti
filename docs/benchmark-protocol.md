# Benchmark Protocol v2 — Qwen4-35B-A3B-Cyber-Q4_K_M (RTX 5070 Ti)

## Frozen Contract

- **Model**: `sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` (`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`, rev `2632aa1e9d49e6f005868d53ce26115cf102750d`, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`).
- **Context / Max Gen**: `131,072` / `16,384` tokens (frozen; `SUSTAINED_32K` is capped to `SUSTAINED_16K` to enforce the 16,384-token max-generation contract).
- **Sampling**: `temperature = 0.0` (deterministic greedy) across all engines, with mandatory 0-diff parity check (`nospec` vs `dflash2`).
- **Execution Discipline**: Persistent `--serve-stdin` / HTTP server session (no per-prompt reload bias), mandatory post-load `/proc/<pid>/io` `read_bytes` delta (must be `0` B during inference), peak VRAM (`nvidia-smi`), Host RSS, GPU power/temp, and 3-trial median + IQR on `<= 2K` workloads.

## Standardized Workload Matrix

| Workload | Status | Max Gen | Purpose & Fidelity Gate |
|---|---|---:|---|
| `RUST_1K` | Keep | 1,024 | Novel systems code generation (low copy rate) |
| `CODE_1K` | Standardized | 1,024 | Canonical non-Rust (C/Python) novel code generation |
| `CODE_EDIT_1K` | Keep | 1,024 | Refactoring & bug fixing |
| `VERBATIM_EDIT` | Renamed (ex-`AGENTIC_EDIT`) | 1,024 | Isolates copy-assisted / hybrid-copy decoding honestly |
| `CYBER_AUDIT_1K` | Keep (Domain Gate) | 1,024 | Authorized security audit (verifies Cyber-Q4_K_M non-refusal + technical accuracy) |
| `SUSTAINED_2K` | Keep | 2,048 | Historical Wave 42–54 continuity |
| `SUSTAINED_16K` | Tweaked (ex-`SUSTAINED_32K`) | 16,384 | Long-generation thermal/throughput stability within frozen 16K gen ceiling |
| `AGENTIC_REAL` | Added | 4 × 512 | Multi-turn repo loop (inspect → plan → diff → test-fix) testing dynamic expert residency |
| `REASONING_4K` | Added | 4,096 | High-entropy `<think>` reasoning (worst-case DFlash2 acceptance stress test) |
| `TOOL_CALLING` | Added | 512 | Structured multi-tool JSON schema validation (automated JSON/schema parse gate) |
| `OCC_8K..124K` | Keep | 256 | Occupied context sweep (`8K, 16K, 32K, 64K, 96K, 124K`) + exact needle retrieval |
| `OCC_112K_GEN_16K` | Keep | 16,384 | Exact `131,072` ceiling (`114,600` occupied input + `16,384` full generation + needle) |
