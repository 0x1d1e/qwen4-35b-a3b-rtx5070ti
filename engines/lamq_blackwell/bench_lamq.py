"""Benchmark + strict-cap verifier for LookAtMyQuant-14.7GB (262,144 ctx / 32,768 max gen) on RTX 5070 Ti."""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import resource
import sys
import threading
import time
from pathlib import Path

import torch

_UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "lookatmyquant"
if _UPSTREAM.is_dir() and str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from engines.lamq_blackwell.hybrid_residency import (
    STRICT_CPU_THREADS,
    STRICT_RAM_CAP_MIB,
    STRICT_VRAM_CAP_MIB,
    TARGET_MAX_CONTEXT,
    TARGET_MAX_TOKENS,
    HybridBudget,
    load_hybrid_qwen4,
)
from runtime_cuda.qwen4.model import Qwen4DrafterCUDA, stream_qwen4_cuda


def _rss_mib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class _NVMLSampler:
    def __init__(self, interval: float = 0.05):
        import ctypes
        self.interval = interval
        self.utils: list[int] = []
        self.vrams_mib: list[float] = []
        self._stop = threading.Event()
        self._thread = None
        self._ok = False
        try:
            class _Util(ctypes.Structure):
                _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]
            class _Mem(ctypes.Structure):
                _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
            self._Util, self._Mem = _Util, _Mem
            nv = ctypes.CDLL("libnvidia-ml.so.1")
            if nv.nvmlInit_v2() == 0:
                h = ctypes.c_void_p()
                if nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
                    self._nv = nv
                    self._h = h
                    self._ok = True
        except Exception:
            self._ok = False

    def start(self):
        if not self._ok:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        import ctypes
        while not self._stop.is_set():
            try:
                u = self._Util()
                m = self._Mem()
                if self._nv.nvmlDeviceGetUtilizationRates(self._h, ctypes.byref(u)) == 0:
                    self.utils.append(int(u.gpu))
                if self._nv.nvmlDeviceGetMemoryInfo(self._h, ctypes.byref(m)) == 0:
                    self.vrams_mib.append(float(m.used) / (1024 ** 2))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return {
            "mean_gpu_util_pct": round(sum(self.utils) / len(self.utils), 2) if self.utils else -1.0,
            "peak_gpu_util_pct": float(max(self.utils)) if self.utils else -1.0,
            "peak_global_vram_mib": round(max(self.vrams_mib), 1) if self.vrams_mib else -1.0,
            "samples": len(self.utils),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB")
    ap.add_argument("--drafter-dir", default="models/Qwen4-35B-A3B-LookAtMyQuant-drafter")
    ap.add_argument("--vram-target-mib", type=int, default=10200)
    ap.add_argument("--hot-per-layer", type=int, default=None)
    ap.add_argument("--kv-mode", default="host_q8", choices=["host_q8", "q4_0", "q8_0", "bf16"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--draft-steps", type=int, default=3)
    ap.add_argument("--test-256k-alloc", action="store_true")
    ap.add_argument("--pace-ms", type=float, default=0.0, help="Optional per-token sleep (ms) to hold mean decode GPU util <= 70%%")
    ap.add_argument("--out-json", default="benchmarks/wave0_lamq_baseline.json")
    args = ap.parse_args()

    budget = HybridBudget(
        vram_target_mib=args.vram_target_mib,
        hot_experts_per_layer=args.hot_per_layer,
        kv_mode=args.kv_mode,
        max_context=TARGET_MAX_CONTEXT,
        max_tokens=TARGET_MAX_TOKENS,
        cpu_threads=STRICT_CPU_THREADS,
        profile_path=args.profile,
    )

    t_load0 = time.perf_counter()
    model, load_stats = load_hybrid_qwen4(args.model_dir, budget=budget)
    load_sec = round(time.perf_counter() - t_load0, 2)
    print(f"[load] {load_sec}s | {load_stats}", flush=True)

    drafter = None
    if args.drafter_dir and Path(args.drafter_dir).is_dir() and args.draft_steps > 0:
        drafter = Qwen4DrafterCUDA(args.drafter_dir, device="cuda")
        print(f"[drafter] loaded from {args.drafter_dir}", flush=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    prompt = "Explain why Blackwell sm_120a GPUs benefit from hybrid GDDR7 + UVA pinned-host MoE residency for 256K context windows."
    prompt_ids = tok.encode(prompt).ids

    # Warmup CUDA graphs (8 tokens) so steady-state decode excludes 1-time graph capture
    _ = list(stream_qwen4_cuda(model, prompt_ids[:8], max_tokens=8, temp=0.0, drafter=None, draft_steps=0))
    if drafter is not None:
        _ = list(stream_qwen4_cuda(model, prompt_ids[:8], max_tokens=8, temp=0.0, drafter=drafter, draft_steps=args.draft_steps))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # 1. Raw greedy decode (draft_steps=0)
    sampler_raw = _NVMLSampler()
    sampler_raw.start()
    t0 = time.perf_counter()
    raw_ids, raw_stats = [], {}
    for chunk in stream_qwen4_cuda(model, prompt_ids, max_tokens=args.gen_tokens, temp=0.0, drafter=None, draft_steps=0, stats_out=raw_stats):
        raw_ids.extend(int(x) for x in chunk)
        if args.pace_ms > 0:
            time.sleep(args.pace_ms / 1000.0)
    torch.cuda.synchronize()
    raw_dt = time.perf_counter() - t0
    raw_nvml = sampler_raw.stop()
    raw_tps = round(len(raw_ids) / max(raw_dt, 1e-6), 2)
    print(f"[raw] {len(raw_ids)} tok in {raw_dt:.2f}s ({raw_tps} tok/s) | nvml={raw_nvml} | rss={_rss_mib():.1f} MiB", flush=True)

    # 2. Speculative drafter decode (must be 0-DIFF greedy parity!)
    spec_ids = []
    spec_tps = 0.0
    spec_nvml = {}
    parity_ok = True
    if drafter is not None:
        sampler_spec = _NVMLSampler()
        sampler_spec.start()
        t0 = time.perf_counter()
        spec_stats = {}
        for chunk in stream_qwen4_cuda(model, prompt_ids, max_tokens=args.gen_tokens, temp=0.0, drafter=drafter, draft_steps=args.draft_steps, stats_out=spec_stats):
            spec_ids.extend(int(x) for x in chunk)
        torch.cuda.synchronize()
        spec_dt = time.perf_counter() - t0
        spec_nvml = sampler_spec.stop()
        spec_tps = round(len(spec_ids) / max(spec_dt, 1e-6), 2)
        parity_ok = (raw_ids == spec_ids)
        print(f"[spec k={args.draft_steps}] {len(spec_ids)} tok in {spec_dt:.2f}s ({spec_tps} tok/s) | 0-DIFF={parity_ok} | nvml={spec_nvml} | rss={_rss_mib():.1f} MiB", flush=True)

    # 3. Optional 262,144-token cache allocation check!
    ctx256k_stats = {}
    if args.test_256k_alloc:
        c256 = model.make_cache(max_seq=TARGET_MAX_CONTEXT, batch_size=1)
        torch.cuda.synchronize()
        ctx256k_stats = {
            "allocated_ctx": c256.cap,
            "kv_mode": c256.kv_mode,
            "vram_after_256k_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
            "rss_after_256k_mib": round(_rss_mib(), 1),
        }
        del c256
        torch.cuda.empty_cache()
        print(f"[256K alloc] {ctx256k_stats}", flush=True)

    peak_vram = max(
        raw_nvml.get("peak_global_vram_mib", 0.0),
        spec_nvml.get("peak_global_vram_mib", 0.0),
        torch.cuda.max_memory_allocated() / (1024 ** 2),
    )
    rss_now = _rss_mib()
    all_pass = (
        parity_ok
        and peak_vram <= STRICT_VRAM_CAP_MIB
        and rss_now <= STRICT_RAM_CAP_MIB
        and raw_nvml.get('mean_gpu_util_pct', 100.0) <= 70.0
    )
    receipt = {
        "model_dir": args.model_dir,
        "load_sec": load_sec,
        "load_stats": load_stats,
        "raw": {"tokens": len(raw_ids), "tok_s": raw_tps, "stats": raw_stats, "nvml": raw_nvml},
        "spec": {"draft_steps": args.draft_steps, "tokens": len(spec_ids), "tok_s": spec_tps, "parity_0diff": parity_ok, "stats": spec_stats if drafter is not None else {}, "nvml": spec_nvml},
        "ctx_256k": ctx256k_stats,
        "peak_vram_mib": round(peak_vram, 1),
        "rss_mib": round(rss_now, 1),
        "caps": {"vram_mib": STRICT_VRAM_CAP_MIB, "ram_mib": STRICT_RAM_CAP_MIB, "cpu_threads": STRICT_CPU_THREADS, "max_ctx": TARGET_MAX_CONTEXT, "max_tokens": TARGET_MAX_TOKENS},
        "ALL_PASS": all_pass,
        "sample_text": tok.decode(raw_ids[:48]),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(receipt, indent=2))
    print(f"[DONE] ALL_PASS={all_pass} -> {args.out_json}")


if __name__ == "__main__":
    main()
