"""Profile per-layer MoE expert routing frequencies on Qwen4-35B-A3B-LookAtMyQuant-14.7GB."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

_UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "lookatmyquant"
if _UPSTREAM.is_dir() and str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from engines.lamq_blackwell.hybrid_residency import HybridBudget, load_hybrid_qwen4
from runtime_cuda.qwen4.model import stream_qwen4_cuda

CALIB_PROMPTS = [
    # Systems / CUDA / GPU
    "Write a concise technical explanation of how CUDA Graphs, Unified Virtual Addressing (UVA), and paged KV caches work together on NVIDIA Blackwell sm_120a GPUs to serve 256K context windows within a 70% VRAM budget.",
    # Python / Algorithms
    "Implement a thread-safe LRU cache in Python with O(1) get and put operations, type annotations, and explain its memory overhead and edge cases.",
    # Rust / Low-level
    "Explain Rust's Pin<P> and Unpin traits with a concrete async state machine example showing why self-referential futures cannot be moved after polling.",
    # Math / Probability
    "Prove that for any positive integers n and k, the sum of binomial coefficients C(n, 0) + C(n, 1) + ... + C(n, n) equals 2^n, and derive the variance of a binomial distribution.",
    # SQL / Databases
    "Design a normalized PostgreSQL schema for a multi-tenant ledger with idempotent double-entry transactions, indexing strategy for time-range queries, and isolation level trade-offs.",
    # Security / Networking
    "Compare TLS 1.3 handshake latency with TLS 1.2, detailing 0-RTT replay risks, forward secrecy via ephemeral ECDHE, and ALPN negotiation.",
    # ML / Quantization
    "Compare Lloyd-Max scalar quantization, Trellis-coded vector quantization with Randomized Hadamard Transforms, and NVFP4 microscaling for MoE weight compression.",
    # General / Structured reasoning
    "Outline a step-by-step incident response runbook for diagnosing a sudden p99 latency spike in a distributed inference cluster.",
    # JSON / Tool-Calling
    '{"tool": "execute_sql", "arguments": {"query": "SELECT tenant_id, SUM(amount_cents) FROM ledger_entries WHERE created_at >= NOW() - INTERVAL \'7 days\' GROUP BY tenant_id ORDER BY 2 DESC LIMIT 10;"}} Explain how to validate this tool call safely and emit a structured JSON error schema.',
    # C++ / CUDA Kernel
    "Write a Blackwell sm_120a CUDA warp-level reduction kernel using __shfl_down_sync and cp.async.bulk.tensor for BF16 RMSNorm, explaining bank-conflict avoidance.",
    # Qwen4 Chat Template / Multi-turn
    "<|im_start|>system\nYou are a concise principal systems engineer.<|im_end|>\n<|im_start|>user\nCompare epoll edge-triggered vs io_uring SQPOLL for a high-throughput HTTP/2 reverse proxy.<|im_end|>\n<|im_start|>assistant\n",
    # Code Review / Debugging
    "Review this Python async bug: a shared asyncio.Lock is acquired before awaiting an unbounded HTTP stream while a background health-check coroutine tries to acquire the same lock. Propose a lock-free fix.",
]


def main():
    model_dir = "models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB"
    out_path = Path("profiles/lamq_14_7gb_hot_experts.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    budget = HybridBudget(vram_target_mib=9600, kv_mode="host_q8", profile_path=str(out_path) if out_path.exists() else None)
    model, stats = load_hybrid_qwen4(model_dir, budget=budget)
    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    n_layers = len(model.layers)
    n_experts = model.config.num_experts
    counts = np.zeros((n_layers, n_experts), dtype=np.int64)

    # Hook PackedQwen4MoE.__call__ on the CLASS (Python resolves __call__ on type, not instance!)
    from runtime_cuda.qwen4.model import PackedQwen4MoE
    orig_cls_call = PackedQwen4MoE.__call__
    def hooked_cls_call(self, hidden_states):
        with torch.no_grad():
            x2 = hidden_states.reshape(-1, self.H).float()
            logits = x2 @ self.router_w.t()
            _, topk_idx = torch.topk(logits, self.cfg.num_experts_per_tok, dim=-1)
            ids = topk_idx.reshape(-1).cpu().numpy()
            np.add.at(counts[self.layer_idx], ids, 1)
        return orig_cls_call(self, hidden_states)
    PackedQwen4MoE.__call__ = hooked_cls_call

    t0 = time.perf_counter()
    total_tokens = 0
    for i, prompt in enumerate(CALIB_PROMPTS):
        pids = tok.encode(prompt).ids
        gen = []
        # Disable CUDA graph during profiling so Python hook runs every token
        for chunk in stream_qwen4_cuda(model, pids, max_tokens=48, temp=0.0, drafter=None, draft_steps=0, use_cuda_graph=False):
            gen.extend(chunk)
        total_tokens += len(pids) + len(gen)
        print(f"[calib {i+1}/{len(CALIB_PROMPTS)}] prompt={len(pids)} gen={len(gen)} total={total_tokens}", flush=True)

    # Compute rankings & theoretical hit rate at hot_k=144
    rankings = []
    hit_rates_144 = []
    for li in range(n_layers):
        order = np.argsort(-counts[li], kind="stable").tolist()
        rankings.append(order)
        tot = int(counts[li].sum())
        hot_sum = int(counts[li][order[:144]].sum()) if tot > 0 else 0
        hit_rates_144.append(hot_sum / max(tot, 1))

    mean_hit = float(np.mean(hit_rates_144))
    min_hit = float(np.min(hit_rates_144))
    max_hit = float(np.max(hit_rates_144))
    print(f"[DONE in {time.perf_counter()-t0:.1f}s] total_tokens={total_tokens} | top-144/256 hit rate: mean={mean_hit*100:.2f}% (min={min_hit*100:.2f}%, max={max_hit*100:.2f}%)", flush=True)

    payload = {
        "model": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
        "num_layers": n_layers,
        "num_experts": n_experts,
        "calib_prompts": len(CALIB_PROMPTS),
        "total_tokens": total_tokens,
        "top144_mean_hit_rate": round(mean_hit, 4),
        "top144_min_hit_rate": round(min_hit, 4),
        "top144_max_hit_rate": round(max_hit, 4),
        "layers": rankings,
        "counts": counts.tolist(),
    }
    out_path.write_text(json.dumps(payload))
    print(f"Saved -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
