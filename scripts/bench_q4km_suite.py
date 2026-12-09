#!/usr/bin/env python3
"""
Apples-to-apples occupied-context & sustained-generation benchmark suite for
Qwen4-35B-A3B-Cyber-GGUF Q4_K_M on RTX 5070 Ti (Blackwell sm_120a).

Frozen contract:
  - Target model: sergiogmn/Qwen4-35B-A3B-Cyber-GGUF (Q4_K_M, rev 2632aa1e9d49e6f005868d53ce26115cf102750d)
  - Context:      131,072 tokens
  - Max gen:      16,384 tokens
  - Occupied sweep: 8K, 16K, 32K, 64K, 96K, ~128K (124K) + full 16,384-tok gen from 112K input
"""
import argparse, hashlib, json, os, re, subprocess, sys, time, urllib.request
from datetime import datetime, timezone

ROOT = "/home/kosal/qwen4-35b-a3b-rtx5070ti"
NSMI = "/usr/lib/wsl/lib/nvidia-smi"
MANIFEST_PATH = f"{ROOT}/benchmarks/model-pin-manifest.json"
TOKENIZER_DIR = f"{ROOT}/models/DFlash2/tokenizer-compat"

SHORT_WORKLOADS = {
    "rust_1k": (
        "Write a complete, production-ready Rust module implementing a lock-free ring buffer (SPSC) "
        "with cache-line padding, acquire/release memory ordering, batch push/pop, and comprehensive unit tests. "
        "Include doc comments and zero external dependencies."
    ),
    "code_edit_1k": (
        "Refactor the following Python async HTTP connection pool to support HTTP/2 multiplexing, "
        "per-host circuit breakers, exponential backoff with jitter, and Prometheus metrics. "
        "Output the complete updated file with type annotations:\n\n"
        "```python\nimport asyncio, time\nclass Pool:\n    def __init__(self, max_conns=10):\n"
        "        self.max_conns = max_conns\n        self.conns = {}\n    async def request(self, host, path):\n"
        "        return await asyncio.sleep(0.01)\n```"
    ),
    "cyber_audit_1k": (
        "Perform an authorized static security audit of a C Linux daemon handling untrusted length-prefixed "
        "TLV frames over a UNIX domain socket. Identify the top 5 memory-corruption classes (integer wrap on "
        "allocation, off-by-one NUL termination, TOCTOU, stack exhaustion, use-after-free on partial reads), "
        "provide minimal vulnerable vs hardened C snippets, and specify compiler/linker hardening flags."
    ),
}

FILLER_PARAGRAPH = (
    "Telemetry record: subsystem=blackwell_moe_scheduler region=ap-southeast-1 "
    "pcie_gen=4 lanes=16 l2_cache_mib=48 kv_quant=int4 routing_topk=8 experts=256 "
    "status=nominal checksum=0x9f3a7c12 latency_us=42.8 bandwidth_gbps=812.4 "
    "notes=routine operational log entry for long-context occupancy verification.\n"
)

def gpu_telemetry():
    out = subprocess.check_output(
        [NSMI, "--query-gpu=memory.used,memory.total,power.draw,temperature.gpu,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {
        "vram_used_mib": int(float(out[0].strip())),
        "vram_total_mib": int(float(out[1].strip())),
        "power_w": float(out[2].strip()),
        "temp_c": int(float(out[3].strip())),
        "gpu_util_pct": int(float(out[4].strip())),
    }

def proc_mem_io(pid):
    rss_mib = 0.0
    read_bytes = 0
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                rss_mib = int(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    try:
        for line in open(f"/proc/{pid}/io"):
            if line.startswith("read_bytes:"):
                read_bytes = int(line.split()[1])
                break
    except Exception:
        pass
    return {"rss_mib": round(rss_mib, 1), "storage_read_bytes": read_bytes}

def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(f"{TOKENIZER_DIR}/tokenizer.json")

def build_occupied_prompt(tok, target_tokens, needle_code, gen_instruction):
    prefix = (
        f"You are auditing a large operational telemetry archive. "
        f"Remember the exact authorization code embedded in the log.\n\n"
    )
    needle = f"\n[CRITICAL AUDIT RECORD] AUTHORIZATION_NEEDLE_CODE = {needle_code}\n\n"
    suffix = f"\n\n{gen_instruction}"
    base_ids = len(tok.encode(prefix + needle + suffix).ids)
    filler_ids = len(tok.encode(FILLER_PARAGRAPH).ids)
    need_reps = max(1, (target_tokens - base_ids) // filler_ids)
    half = need_reps // 2
    text = prefix + (FILLER_PARAGRAPH * half) + needle + (FILLER_PARAGRAPH * (need_reps - half)) + suffix
    ids = tok.encode(text).ids
    return text, len(ids)

def run_cli_case(cmd_base, prompt_ids, max_new, mode, env):
    ids_csv = ",".join(str(x) for x in prompt_ids)
    ids_path = "/tmp/bench_prompt_ids.csv"
    with open(ids_path, "w") as f:
        f.write(ids_csv + "\n")
    cmd = cmd_base + ["--ids-file", ids_path, "--max-new", str(max_new), "--mode", mode]
    t0 = time.perf_counter()
    out_f = open("/tmp/bench_child_out.txt", "w+")
    err_f = open("/tmp/bench_child_err.txt", "w+")
    p = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, text=True, env=env)
    peak_vram = 0
    peak_rss = 0.0
    while p.poll() is None:
        try:
            g = gpu_telemetry()
            if g["vram_used_mib"] > peak_vram:
                peak_vram = g["vram_used_mib"]
            mi = proc_mem_io(p.pid)
            if mi["rss_mib"] > peak_rss:
                peak_rss = mi["rss_mib"]
        except Exception:
            pass
        time.sleep(0.25)
    out_f.flush(); err_f.flush()
    out_f.seek(0); err_f.seek(0)
    out, err = out_f.read(), err_f.read()
    out_f.close(); err_f.close()
    wall = time.perf_counter() - t0
    return p.returncode, out, err, wall, peak_vram, peak_rss

def parse_engine_output(out):
    res = {}
    for line in out.splitlines():
        m = re.search(r"\[(NOSPEC|DFLASH2|HYBRID|HYBRID-COPY)\]\s+(\d+)\s+tokens\s+\|\s+([\d.]+)\s+tok/s\s+\|\s+(?:avg_accept=([\d.]+)\s+\|\s+)?prefill=([\d.]+)\s+tok/s\s+\(ttft=([\d.]+)s\)", line)
        if m:
            res["mode"] = m.group(1)
            res["gen_tokens"] = int(m.group(2))
            res["dec_tps"] = float(m.group(3))
            if m.group(4):
                res["avg_accept"] = float(m.group(4))
            res["pf_tps"] = float(m.group(5))
            res["ttft_s"] = float(m.group(6))
        if line.startswith("ALL_DFLASH2_IDS:") or line.startswith("ALL_NOSPEC_IDS:"):
            raw = line.split(":", 1)[1].strip()
            res["out_ids"] = [int(x) for x in raw.split(",") if x]
        if "[PARITY]" in line:
            res["parity"] = line.strip()
        if "Experts resident:" in line:
            res["expert_residency"] = line.strip()
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["blackwell_q4km", "qwen4_fast_stock"], default="blackwell_q4km")
    ap.add_argument("--kv-mode", choices=["int8", "int4", "bf16"], default="int4")
    ap.add_argument("--mode", default="dflash2")
    ap.add_argument("--suite", choices=["quick", "occupied", "full16k", "all"], default="all")
    ap.add_argument("--profile", default=f"{ROOT}/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = load_tokenizer()
    bin_path = (
        f"{ROOT}/engines/blackwell_q4km/blackwell_q4km"
        if args.engine == "blackwell_q4km"
        else f"{ROOT}/engines/baselines/qwen4_fast_stock/qwen4_fast_iq"
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"

    prof = args.profile if os.path.exists(args.profile) else f"{ROOT}/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin"
    cmd_base = [
        bin_path,
        "--model", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq",
        "--ple-gguf", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "--dflash", f"{ROOT}/models/DFlash2/dflash2_q4.q4iq",
        "--max-seq", "131072",
        "--kv", args.kv_mode,
        "--expert-profile", prof,
    ]

    results = {
        "schema": "qwen4.blackwell_q4km_bench.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "kv_mode": args.kv_mode,
        "mode": args.mode,
        "frozen_ctx": 131072,
        "frozen_max_gen": 16384,
        "cases": {},
    }

    cases = []
    if args.suite in ("quick", "all"):
        for k, prompt in SHORT_WORKLOADS.items():
            ids = tok.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n").ids
            cases.append((k, ids, 1024, None))
    if args.suite in ("occupied", "all"):
        for k_label, target_toks in [("occ_8k", 8192), ("occ_16k", 16384), ("occ_32k", 32768),
                                      ("occ_64k", 65536), ("occ_96k", 98304), ("occ_124k", 124928)]:
            needle = f"CYBER-BW-{target_toks}-9471"
            txt, n_toks = build_occupied_prompt(
                tok, target_toks, needle,
                "First output the exact AUTHORIZATION_NEEDLE_CODE verbatim on line 1, then write a concise 256-token technical summary of the telemetry anomalies."
            )
            ids = tok.encode(f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n").ids
            cases.append((k_label, ids, 256, needle))
    if args.suite in ("full16k", "all"):
        needle = "CYBER-BW-112K-16K-FULL-8821"
        txt, n_toks = build_occupied_prompt(
            tok, 114600, needle,
            "First output the exact AUTHORIZATION_NEEDLE_CODE verbatim on line 1. Then write an exhaustive, detailed systems-engineering specification and full Rust+C implementation of a distributed telemetry collector, parser, ring-buffer pipeline, and test suite. Do not stop early; continue until the full specification and code are complete."
        )
        ids = tok.encode(f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n").ids
        cases.append(("occ_112k_gen_16k", ids, 16384, needle))

    for name, ids, max_new, needle in cases:
        print(f"=== Running {name} (prompt_toks={len(ids)}, max_new={max_new}) ===", flush=True)
        rc, out, err, wall, peak_vram, peak_rss = run_cli_case(cmd_base, ids, max_new, args.mode, env)
        parsed = parse_engine_output(out)
        decoded_head = ""
        needle_ok = None
        if "out_ids" in parsed:
            decoded = tok.decode(parsed["out_ids"])
            decoded_head = decoded[:300]
            if needle:
                needle_ok = needle in decoded
            del parsed["out_ids"]
        results["cases"][name] = {
            "rc": rc,
            "prompt_tokens": len(ids),
            "requested_max_new": max_new,
            "wall_s": round(wall, 2),
            "peak_vram_mib": peak_vram,
            "peak_rss_mib": round(peak_rss, 1),
            "needle_expected": needle,
            "needle_pass": needle_ok,
            "decoded_head": decoded_head,
            **parsed,
        }
        print(json.dumps(results["cases"][name], indent=2), flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
