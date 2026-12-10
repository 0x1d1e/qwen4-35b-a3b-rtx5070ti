import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
"""Blackwell sm_120a hybrid VRAM/UVA engine for Qwen4-35B-A3B-LookAtMyQuant-14.7GB (256K ctx / 32K gen)."""
from .hybrid_residency import (
    STRICT_VRAM_CAP_MIB,
    STRICT_RAM_CAP_MIB,
    STRICT_CPU_THREADS,
    TARGET_MAX_CONTEXT,
    TARGET_MAX_TOKENS,
    HybridBudget,
    load_hybrid_qwen4,
)
