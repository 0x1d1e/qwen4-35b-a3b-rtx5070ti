#!/usr/bin/env python3
"""Wave 54 — Controlled Engine Comparison (llama.cpp SM120a vs qwen4_fast_iq).

Runs engines/llama.cpp/build-sm120/bin/llama-server on the EXACT SAME canonical
prompts (rust_1k, code_edit_1k, sustained_2k), same Sub10G-MTP weights + DFlash2 Q8_0,
same 128K context, Q4_0 KV cache, temp=0, 5 repeated trials per workload, with live
before/after VRAM delta, host RSS, power, TTFT, decode TPS, and wall TPS.
"""
import argparse, json, os, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engines/llama.cpp/build-sm120/bin/llama-server"
MODEL = ROOT / "models/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf"
DRAFT = ROOT / "models/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
NSMI = "/usr/lib/wsl/lib/nvidia-smi"

sys.path.insert(0, str(ROOT / "scripts"))
from bench_wave import CANONICAL_PROMPTS

def nsmi():
    out = subprocess.check_output(
        [NSMI, "--query-gpu=memory.used,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current",
         "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0]
    p = [x.strip() for x in out.split(",")]
    return {"vram_mib": int(float(p[0])), "power_w": float(p[1]), "temp_c": int(float(p[2])),
            "pcie_gen": int(p[3]), "pcie_width": int(p[4])}

def proc_rss_mib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0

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
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--port", type=int, default=18084)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    before = nsmi()
    cmd = [
        str(BIN),
        "-m", str(MODEL),
        "-md", str(DRAFT),
        "-ngl", "99", "-ngld", "99",
        "-c", str(args.ctx),
        "-ctk", "q4_0", "-ctv", "q4_0",
        "-fa", "on",
        "-np", "1",
        "--spec-type", "draft-dflash2",
        "-ot", "per_layer_token_embd\\.weight=CPU,token_embd\\.weight=CPU",
        "--spec-draft-n-max", "7", "--spec-draft-n-min", "1",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.9/lib64:/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["GGML_CUDA_FORCE_MMQ"] = "1"
    logf = open("/tmp/w54_llama_server.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)

    base = f"http://127.0.0.1:{args.port}"
    try:
        # Wait for /health
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n" + Path("/tmp/w54_llama_server.log").read_text()[-1500:])
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server health timeout")

        after = nsmi()
        rss_mib = proc_rss_mib(proc.pid)
        proc_vram_mib = after["vram_mib"] - before["vram_mib"]
        print(f"READY llama.cpp 128K | VRAM delta={proc_vram_mib} MiB ({proc_vram_mib/1024:.2f} GiB) | RSS={rss_mib} MiB", flush=True)

        workloads = {}
        for pname in ["rust_1k", "code_edit_1k", "sustained_2k"]:
            ptxt, max_new = CANONICAL_PROMPTS[pname]
            raw_prompt = f"<|im_start|>user\n{ptxt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            rows = []
            for ti in range(args.trials):
                payload = json.dumps({
                    "prompt": raw_prompt,
                    "n_predict": max_new,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": False,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                }).encode()
                req = urllib.request.Request(f"{base}/completion", data=payload, headers={"Content-Type": "application/json"})
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=180) as r:
                    res = json.loads(r.read().decode())
                dt = time.perf_counter() - t0
                g = nsmi()
                tim = res.get("timings", {})
                n_prompt = int(tim.get("prompt_n", 0))
                n_pred = int(tim.get("predicted_n", 0))
                pf_ms = float(tim.get("prompt_ms", 0.0))
                dec_tps = float(tim.get("predicted_per_second", 0.0))
                pf_tps = float(tim.get("prompt_per_second", 0.0))
                rows.append({
                    "prompt_tokens": n_prompt,
                    "output_tokens": n_pred,
                    "occupied_tokens": n_prompt + n_pred,
                    "pf_tps": pf_tps,
                    "dec_tps": dec_tps,
                    "wall_tps": round(n_pred / dt, 2) if dt > 0 else 0.0,
                    "ttft_ms": round(pf_ms, 2),
                    "power_w": g["power_w"],
                })
            w = {
                "prompt_tokens": rows[-1]["prompt_tokens"],
                "max_new": max_new,
                "output_tokens_median": round(statistics.median([r["output_tokens"] for r in rows]), 1),
                "occupied_tokens_median": round(statistics.median([r["occupied_tokens"] for r in rows]), 1),
                "n_trials": args.trials,
                "dec_tps": summarize([r["dec_tps"] for r in rows]),
                "wall_tps": summarize([r["wall_tps"] for r in rows]),
                "pf_tps": summarize([r["pf_tps"] for r in rows]),
                "ttft_ms": summarize([r["ttft_ms"] for r in rows]),
                "power_w": summarize([r["power_w"] for r in rows]),
            }
            workloads[pname] = w
            print(
                f"[llama.cpp] {pname:14s}: dec={w['dec_tps']['median']:6.2f} (IQR {w['dec_tps']['iqr']:.2f}) | "
                f"wall={w['wall_tps']['median']:6.2f} | ttft={w['ttft_ms']['median']:6.1f}ms | "
                f"out={int(w['output_tokens_median'])} | pwr={w['power_w']['median']:.1f}W",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        logf.close()

    receipt = {
        "schema": "qwen4.engine_compare.v1",
        "wave": "54",
        "date": time.strftime("%Y-%m-%d"),
        "engine": {
            "name": "llama.cpp (SM120a all-MMQ)",
            "binary": str(BIN.relative_to(ROOT)),
            "model": MODEL.name,
            "draft": DRAFT.name,
            "allocated_context": args.ctx,
            "kv": "q4_0",
            "flags": ["-ngl", "99", "-ngld", "99", "-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on", "--spec-type", "draft-dflash2", "-ot", "per_layer_token_embd\\.weight=CPU,token_embd\\.weight=CPU", "--spec-draft-n-max", "7", "GGML_CUDA_FORCE_MMQ=1"],
        },
        "telemetry": {
            "vram_before_mib": before["vram_mib"],
            "vram_after_mib": after["vram_mib"],
            "proc_vram_mib": proc_vram_mib,
            "proc_vram_gib": round(proc_vram_mib / 1024.0, 3),
            "host_rss_mib": rss_mib,
            "pcie_link": f"Gen{after['pcie_gen']} x{after['pcie_width']}",
        },
        "workloads": workloads,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"SAVED {args.out}", flush=True)

if __name__ == "__main__":
    main()
