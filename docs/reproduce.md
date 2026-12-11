# Reproduction Guide

## 1. Prerequisites
- **GPU**: NVIDIA RTX 5070 Ti (`16,303 MiB`, Blackwell `sm_120a`) + CUDA Toolkit `12.8+` (`nvcc`, `libcublas`).
- **CPU**: x86_64 with AVX2 + AVX-VNNI (tested on Intel Core i7-14700F, capped at `12` threads).
- **Models** (placed under `models/`):
  - **LAMQ (`262K/32K`)**: `models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/` (`manifest.json` + safetensors + Flash PLE).
  - **Cyber (`131K/16K`)**: `models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq` + sibling `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (repacked via `engines/zako/tools/pack_q4km.py`) + `models/DFlash2/dflash2_q4.q4iq`.

## 2. Build Unified `zako` Engine (Zero PyTorch)

```bash
make -C engines/zako -j3
```

Produces three native binaries:
- `engines/zako/zako` — unified auto-detecting CLI dispatcher
- `engines/zako/zako-lamq` — `sm_120a` LookAtMyQuant-14.7GB backend (exact IEEE math)
- `engines/zako/zako-cyber` — `sm_120a` + AVX-VNNI Cyber Q4_K_M + DFlash2 backend

## 3. Run Unit Tests & Release Gate

```bash
pytest -q tests/test_release_gate.py tests/test_serve_worker.py
```

## 4. Run Inference (CLI or Unified OpenAI Server)

```bash
# LAMQ-14.7GB (262K ctx, auto-detected via manifest.json)
./engines/zako/zako \
  --model models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --max-tokens 256 --max-seq 4096

# Cyber Q4_K_M + DFlash2 (131K ctx, auto-detects sibling .gguf PLE + expert profile)
BW_VRAM_CAP_MB=11412 BW_CPU_THREADS=12 ./engines/zako/zako \
  --model models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq --mode df --max-tokens 128

# Unified OpenAI-compatible HTTP server (auto-detects either model)
python3 engines/zako/tools/serve_zako.py \
  --model models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB --port 8000
```

## 5. Regenerate SVG Figures from Receipts

```bash
python3 scripts/gen_zako_svgs.py
```
