#!/usr/bin/env python3
"""Wave 48 — Occupied-Context Sustained Generation Matrix (qwen4_fast_iq).

Measures sustained 1,024-token generation (not short 9-token NIAH retrieval!)
across occupied context depths 8K, 64K, 128K, 192K, and 248K inside a single
256K (--max-seq 262144) int4-KV engine instance with DFlash2 Q8_0.
Respects total context capacity: prompt_tokens + max_new <= 262,144 - 16.
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engines/qwen4_fast/qwen4_fast_iq"
MODEL = ROOT / "models/qwen4_fast/sub10g.q4iq"
PLE = ROOT / "models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
DFLASH = ROOT / "models/qwen4_fast/dflash2_q8.q4iq"
TOK_PATH = ROOT / "models/qwen4_fast/tokenizer-compat/tokenizer.json"

FILLER_PARAGRAPH = (
    "In modern Blackwell GPU inference kernels, warp-level tensor core scheduling "
    "must balance shared-memory bank conflicts, L2 cache residency, and register "
    "file occupancy across 70 streaming multiprocessors. Mixed-bit quantization "
    "packs expert weights into compact 1.75-bit and 2.31-bit super-blocks while "
    "preserving full-precision attention projections and residual pathways. "
    "Sparse top-k indexers compress key vectors into group-4 INT8 descriptors so "
    "long-context decode remains bounded by active KV traffic rather than full "
    "sequence length. "
)

TASK_SUFFIX = (
    "\n\nBased on the engineering notes above, write a detailed, self-contained "
    "Rust implementation of an async ring-buffered telemetry collector with "
    "lock-free atomic counters, sliding-window p50/p95/p99 latency histograms, "
    "bounded backpressure, structured JSON export, and unit tests."
)

def nsmi():
    out = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current",
         "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "vram_mib": int(float(parts[0])),
        "power_w": float(parts[1]),
        "temp_c": int(float(parts[2])),
        "pcie_gen": int(parts[3]),
        "pcie_width": int(parts[4]),
    }

def proc_rss_mib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0

def build_prompt_ids(tok, target_tokens):
    prefix = "<|im_start|>user\n"
    suffix = TASK_SUFFIX + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    pre_ids = tok.encode(prefix, add_special_tokens=False).ids
    suf_ids = tok.encode(suffix, add_special_tokens=False).ids
    fill_ids = tok.encode(FILLER_PARAGRAPH, add_special_tokens=False).ids
    need = max(0, target_tokens - len(pre_ids) - len(suf_ids))
    reps = (need // len(fill_ids)) + 1
    body = (fill_ids * reps)[:need]
    return pre_ids + body + suf_ids

def summarize(vals):
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    q1 = s[n // 4] if n >= 4 else s[0]
    q3 = s[(3 * n) // 4] if n >= 4 else s[-1]
    return {
        "median": round(med, 2),
        "iqr": round(q3 - q1, 2),
        "min": round(min(s), 2),
        "max": round(max(s), 2),
        "stdev": round(statistics.stdev(s), 2) if n >= 2 else 0.0,
        "trials": [round(v, 2) for v in vals],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="8192,65536,131072,196608,253952")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.9/lib64:" + env.get("LD_LIBRARY_PATH", "")

    before = nsmi()
    cmd = [
        str(BIN), "--model", str(MODEL), "--ple-gguf", str(PLE),
        "--dflash", str(DFLASH), "--max-seq", str(args.max_seq),
        "--kv", "int4", "--serve-stdin",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def run_once(mode, max_new, pids):
        t0 = time.perf_counter()
        proc.stdin.write(f"GEN {mode} {max_new} 248044,248046 {','.join(map(str, pids))}\n")
        proc.stdin.flush()
        toks = []
        ttft_ms = None
        pf_tps = dec_tps = avg_acc = 0.0
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Engine died:\n{proc.stderr.read()}")
            s = line.strip()
            if s.startswith("T "):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                toks.extend(int(x) for x in s[2:].split(",") if x)
            elif s.startswith("DONE "):
                parts = s.split()
                n_tok_done = int(parts[1])
                pf_tps = float(parts[2])
                dec_tps = float(parts[3])
                avg_acc = float(parts[4])
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"Engine error: {s}")
        dt = time.perf_counter() - t0
        g = nsmi()
        n_tok = len(toks)
        return toks, {
            "prompt_tokens": len(pids),
            "gen_tokens": n_tok,
            "occupied_tokens": len(pids) + n_tok,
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
        print(f"READY 256K | VRAM delta={proc_vram_mib} MiB ({proc_vram_mib/1024:.2f} GiB) | RSS={rss_mib} MiB", flush=True)

        results = {}
        for d_str in args.depths.split(","):
            depth = int(d_str.strip())
            max_allowed = args.max_seq - depth - 32
            gen_n = min(args.max_new, max_allowed)
            pids = build_prompt_ids(tok, depth)
            label = f"{depth // 1024}K"
            rows = []
            for ti in range(args.trials):
                _, r = run_once("dflash2", gen_n, pids)
                rows.append(r)
            results[label] = {
                "target_prompt_tokens": depth,
                "actual_prompt_tokens": len(pids),
                "max_new_requested": gen_n,
                "actual_gen_tokens_median": round(statistics.median([r["gen_tokens"] for r in rows]), 1),
                "occupied_tokens_median": round(statistics.median([r["occupied_tokens"] for r in rows]), 1),
                "n_trials": args.trials,
                "pf_tps": summarize([r["pf_tps"] for r in rows]),
                "dec_tps": summarize([r["dec_tps"] for r in rows]),
                "wall_tps": summarize([r["wall_tps"] for r in rows]),
                "ttft_ms": summarize([r["ttft_ms"] for r in rows]),
                "avg_acc": summarize([r["avg_acc"] for r in rows]),
                "ms_per_cycle": summarize([r["ms_per_cycle"] for r in rows]),
                "power_w": summarize([r["power_w"] for r in rows]),
            }
            w = results[label]
            print(
                f"{label:5s} (occ={int(w['occupied_tokens_median']):6d}, gen={int(w['actual_gen_tokens_median']):4d}): "
                f"pf={w['pf_tps']['median']:7.1f} | dec={w['dec_tps']['median']:6.2f} (IQR {w['dec_tps']['iqr']:.2f}) | "
                f"wall={w['wall_tps']['median']:6.2f} | ttft={w['ttft_ms']['median']:8.1f}ms | acc={w['avg_acc']['median']:.2f}",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    out = {
        "schema": "qwen4.occupied_sustained.v1",
        "wave": "48",
        "date": time.strftime("%Y-%m-%d"),
        "engine": {
            "binary": str(BIN.relative_to(ROOT)),
            "mode": "dflash2",
            "allocated_context": args.max_seq,
            "kv": "int4",
            "dflash": DFLASH.name,
        },
        "telemetry": {
            "vram_before_mib": before["vram_mib"],
            "vram_after_mib": after["vram_mib"],
            "proc_vram_mib": proc_vram_mib,
            "proc_vram_gib": round(proc_vram_mib / 1024.0, 3),
            "host_rss_mib": rss_mib,
            "pcie_link": f"Gen{after['pcie_gen']} x{after['pcie_width']}",
        },
        "depths": results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"SAVED {args.out}", flush=True)

if __name__ == "__main__":
    main()
