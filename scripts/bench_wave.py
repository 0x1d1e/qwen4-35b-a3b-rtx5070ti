#!/usr/bin/env python3
"""Standardized W47+ 5-trial benchmark & parity harness for qwen4_fast_iq.

Enforces research gates:
- Exact greedy (temp=0) 256-token parity against nospec target
- Minimum N repeated trials (default 5) reporting median, IQR, min, max, stdev
- Records allocated vs occupied context, prefill/decode/wall TPS, TTFT, avg_acc,
  effective ms/cycle, live before/after VRAM delta, process RSS, power, PCIe link.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path("/home/kosal/qwen4-35b-a3b-rtx5070ti")
BIN = ROOT / "engines/qwen4_fast/qwen4_fast_iq"
MODEL = ROOT / "models/qwen4_fast/sub10g.q4iq"
PLE = ROOT / "models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
DF_Q8 = ROOT / "models/qwen4_fast/dflash2_q8.q4iq"
DF_Q4 = ROOT / "models/qwen4_fast/dflash2_q4.q4iq"
TOK_DIR = ROOT / "models/qwen4_fast/tokenizer-compat"
NSMI = "/usr/lib/wsl/lib/nvidia-smi"

CANONICAL_PROMPTS = {
    "rust_1k": (
        "Write a complete, production-ready Rust module implementing a lock-free ring buffer (SPSC) "
        "with cache-line padding, acquire/release memory ordering, batch push/pop, and comprehensive unit tests. "
        "Include doc comments and zero external dependencies.",
        1024,
    ),
    "code_edit_1k": (
        "Refactor the following Python async HTTP connection pool to support HTTP/2 multiplexing, "
        "per-host circuit breakers, exponential backoff with jitter, and Prometheus metrics. "
        "Output the complete updated file with type annotations:\n\n"
        "```python\nimport asyncio, time\nclass Pool:\n    def __init__(self, max_conns=10):\n"
        "        self.max_conns = max_conns\n        self.conns = {}\n    async def request(self, host, path):\n"
        "        return await asyncio.sleep(0.01)\n```",
        1024,
    ),
    "sustained_2k": (
        "Write a complete, self-contained Python 3.12 implementation of a B+ tree key-value store "
        "with page-level CRC32 checksums, write-ahead logging, crash recovery, range iterators, "
        "node split/merge rebalancing, and a thorough test suite covering edge cases.",
        2048,
    ),
}


def nsmi():
    out = subprocess.check_output(
        [
            NSMI,
            "--query-gpu=memory.used,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().split(",")
    return {
        "vram_mib": int(float(out[0].strip())),
        "power_w": float(out[1].strip()),
        "temp_c": int(float(out[2].strip())),
        "pcie_gen": out[3].strip(),
        "pcie_width": out[4].strip(),
    }


def proc_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def summarize(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return {
        "median": round(med, 2),
        "iqr": round(q3 - q1, 2),
        "min": round(s[0], 2),
        "max": round(s[-1], 2),
        "stdev": round(statistics.stdev(s), 2) if n > 1 else 0.0,
        "trials": [round(v, 2) for v in vals],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="dflash2")
    ap.add_argument("--dflash", default=str(DF_Q8))
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--prompts", default="rust_1k,code_edit_1k,sustained_2k")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-wy", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_DIR / "tokenizer.json"))

    def enc(user_text: str) -> list[int]:
        s = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return tok.encode(s, add_special_tokens=False).ids

    before = nsmi()
    proc = subprocess.Popen(
        [
            str(BIN),
            "--model", str(MODEL),
            "--ple-gguf", str(PLE),
            "--dflash", args.dflash,
            "--max-seq", str(args.max_seq),
            "--kv", "int4",
            "--serve-stdin",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def run_once(mode: str, max_new: int, ids: list[int]):
        ids_csv = ",".join(str(x) for x in ids)
        t0 = time.perf_counter()
        proc.stdin.write(f"GEN {mode} {max_new} 248044,248046 {ids_csv}\n")
        proc.stdin.flush()
        toks = []
        ttft_ms = None
        done = None
        while True:
            l = proc.stdout.readline()
            if not l:
                raise RuntimeError(f"Engine died:\n{proc.stderr.read()}")
            if l.startswith("T "):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                toks.extend(int(x) for x in l[2:].strip().split(",") if x)
            elif l.startswith("DONE "):
                done = l.strip().split()
                break
        dt = time.perf_counter() - t0
        g = nsmi()
        n_tok = int(done[1])
        pf_tps = float(done[2])
        dec_tps = float(done[3])
        avg_acc = float(done[4])
        return toks, {
            "prompt_tokens": len(ids),
            "output_tokens": n_tok,
            "occupied_tokens": len(ids) + n_tok,
            "pf_tps": pf_tps,
            "dec_tps": dec_tps,
            "wall_tps": round(n_tok / dt, 2),
            "ttft_ms": round(ttft_ms or 0.0, 2),
            "avg_acc": avg_acc,
            "ms_per_cycle": round((avg_acc / dec_tps) * 1000.0, 3) if dec_tps > 0 else 0.0,
            "power_w": g["power_w"],
            "temp_c": g["temp_c"],
        }

    try:
        while True:
            l = proc.stdout.readline()
            if not l:
                raise RuntimeError(f"Engine died early:\n{proc.stderr.read()}")
            if l.strip() == "READY":
                break
        after = nsmi()
        rss_mib = proc_rss_mib(proc.pid)
        proc_vram_mib = after["vram_mib"] - before["vram_mib"]
        print(f"READY | VRAM delta={proc_vram_mib} MiB ({proc_vram_mib/1024:.2f} GiB) | RSS={rss_mib} MiB", flush=True)

        # 1. Exact 256-token greedy parity gate
        ce_ids = enc(CANONICAL_PROMPTS["code_edit_1k"][0])
        ns_toks, _ = run_once("nospec", 256, ce_ids)
        sp_toks, _ = run_once(args.mode, 256, ce_ids)
        assert ns_toks == sp_toks, f"PARITY FAIL ({args.mode} vs nospec)"
        parity = {
            "prompt": "code_edit_1k",
            "mode": args.mode,
            "tokens": len(ns_toks),
            "exact_match": True,
            "sha256": hashlib.sha256(",".join(map(str, sp_toks)).encode()).hexdigest()[:16],
        }
        print(f"PARITY PASS: {len(sp_toks)}/{len(ns_toks)} ({parity['sha256']})", flush=True)

        # 2. Warmup + N repeated trials per workload
        workloads = {}
        for pname in [x.strip() for x in args.prompts.split(",") if x.strip()]:
            ptxt, max_new = CANONICAL_PROMPTS[pname]
            pids = enc(ptxt)
            trial_rows = []
            for ti in range(args.trials):
                _, row = run_once(args.mode, max_new, pids)
                trial_rows.append(row)
            workloads[pname] = {
                "prompt_tokens": len(pids),
                "max_new": max_new,
                "occupied_tokens": trial_rows[-1]["occupied_tokens"],
                "n_trials": args.trials,
                "dec_tps": summarize([r["dec_tps"] for r in trial_rows]),
                "wall_tps": summarize([r["wall_tps"] for r in trial_rows]),
                "pf_tps": summarize([r["pf_tps"] for r in trial_rows]),
                "ttft_ms": summarize([r["ttft_ms"] for r in trial_rows]),
                "avg_acc": summarize([r["avg_acc"] for r in trial_rows]),
                "ms_per_cycle": summarize([r["ms_per_cycle"] for r in trial_rows]),
                "power_w": summarize([r["power_w"] for r in trial_rows]),
            }
            w = workloads[pname]
            print(
                f"{pname:14s}: dec={w['dec_tps']['median']:6.2f} (IQR {w['dec_tps']['iqr']:.2f}) | "
                f"wall={w['wall_tps']['median']:6.2f} | acc={w['avg_acc']['median']:.3f} | "
                f"cyc={w['ms_per_cycle']['median']:.2f}ms | pwr={w['power_w']['median']:.1f}W",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    receipt = {
        "schema": "qwen4.receipt.v2",
        "wave": args.wave,
        "date": time.strftime("%Y-%m-%d"),
        "notes": args.notes,
        "engine": {
            "binary": str(BIN.relative_to(ROOT)),
            "mode": args.mode,
            "allocated_context": args.max_seq,
            "kv": "int4",
            "dflash": Path(args.dflash).name,
            "patch_sha256": hashlib.sha256((ROOT / "patches/qwen4_fast_iq1s.patch").read_bytes()).hexdigest()[:16],
        },
        "telemetry": {
            "vram_before_mib": before["vram_mib"],
            "vram_after_mib": after["vram_mib"],
            "proc_vram_mib": proc_vram_mib,
            "proc_vram_gib": round(proc_vram_mib / 1024.0, 3),
            "host_rss_mib": rss_mib,
            "pcie_link": f"Gen{after['pcie_gen']} x{after['pcie_width']}",
        },
        "parity_256": parity,
        "workloads": workloads,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
