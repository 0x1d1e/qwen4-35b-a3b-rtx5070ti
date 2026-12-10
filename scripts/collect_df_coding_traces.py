#!/usr/bin/env python3
"""Collect on-policy coding/Rust/Python/C++/tool-calling traces (tok_ids + d_df_taps) for DFlash2 distillation.
Strictly disjoint from scripts/bench_protocol_v2.py benchmark prompts."""
import os, sys, time, json, subprocess
from pathlib import Path
from tokenizers import Tokenizer

ROOT = "/home/kosal/qwen4-35b-a3b-rtx5070ti"
TOK_PATH = f"{ROOT}/models/DFlash2/tokenizer-compat/tokenizer.json"

# 20 diverse coding/systems/tool-calling prompts strictly disjoint from bench_protocol_v2.py
ON_POLICY_PROMPTS = [
    "Write a Rust lock-free MPSC ring buffer with cache-line padding and unit tests.",
    "Implement a Python asyncio rate-limited HTTP fetcher with exponential backoff and jitter.",
    "Write a C++17 B+ tree in-memory index supporting range scans and point deletes.",
    "Implement a Rust CLI argument parser using std::env::args without external crates.",
    "Write a CUDA kernel in C++ for warp-level parallel prefix sum (exclusive scan) over FP32 arrays.",
    "Implement a Python LRU cache with TTL expiration and thread safety using RLock.",
    "Write a Rust parser for a subset of JSON supporting objects, arrays, strings, numbers, and booleans.",
    "Implement a Go HTTP reverse proxy with circuit breaker and health checks.",
    "Write a TypeScript typed event emitter with once, off, and async iterator support.",
    "Implement a C++17 arena allocator with alignment support and RAII scope reset.",
    "Write a Python SQLite migration runner with checksums and transactional rollback.",
    "Implement a Rust binary min-heap priority queue with decrease-key support.",
    "Write a Bash script that monitors disk usage, rotates logs with gzip, and emits JSON metrics.",
    "Implement a Python tokenizer BPE merge trainer on a list of strings.",
    "Write a C++17 thread pool with work-stealing deques and std::future return values.",
    "Implement a Rust TCP echo server with graceful shutdown on SIGINT using mio or std::net.",
    "You have tools: search_code(pattern, path), edit_file(path, old, new), run_tests(target). Output a JSON array of 3 tool calls to find a memory leak in src/cache.rs, patch it, and run cargo test.",
    "You have tools: query_db(sql), export_csv(rows, file), notify(channel, msg). Output a JSON array of 3 tool calls to audit failed logins in the last 24h, export them, and alert #sec-ops.",
    "Refactor this Python function to eliminate O(N^2) string concatenation and add type hints:\ndef build_csv(rows):\n    s = ''\n    for r in rows:\n        line = ''\n        for x in r:\n            line += str(x) + ','\n        s += line[:-1] + '\\n'\n    return s\n",
    "Write a Rust procedural explanation and implementation of CRC32C with a 256-entry lookup table.",
]

def format_chat(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"

def start_engine(dump_path: str | None = None):
    env = os.environ.copy()
    env["BW_VRAM_CAP_MB"] = "10850"
    env["BW_CPU_THREADS"] = "12"
    env["BW_RAM_CAP_MB"] = "15360"
    env["BW_GPU_COLD_PCT"] = "0"
    env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        f"{ROOT}/engines/blackwell_q4km/blackwell_q4km",
        "--model", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq",
        "--ple-gguf", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "--dflash", f"{ROOT}/models/DFlash2/dflash2_q4.q4iq",
        "--expert-profile", f"{ROOT}/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin",
        "--max-seq", "131072", "--kv", "int4", "--serve-stdin",
    ]
    if dump_path:
        cmd += ["--dump-df-traces", dump_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited before READY")
        if line.strip() == "READY":
            return proc

def send_gen(proc, mode: str, max_new: int, ids: list[int]):
    proc.stdin.write(f"GEN {mode} {max_new} - {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    out_ids = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine EOF")
        s = line.strip()
        if s.startswith("T "):
            out_ids.extend(int(x) for x in s.split()[1].split(",") if x)
        elif s.startswith("DONE "):
            return out_ids

def main():
    out_bin = sys.argv[1] if len(sys.argv) > 1 else "/tmp/df_coding_traces.bin"
    tok = Tokenizer.from_file(TOK_PATH)
    t0 = time.monotonic()

    # Step 1: Generate on-policy completions (no trace dump yet so we don't dump prompt-only prefixes)
    print(f"[collect] Starting engine for {len(ON_POLICY_PROMPTS)} on-policy coding generations...", flush=True)
    proc = start_engine(dump_path=None)
    seqs = []
    for idx, p in enumerate(ON_POLICY_PROMPTS):
        p_ids = tok.encode(format_chat(p)).ids
        gen_ids = send_gen(proc, "dflash2", 512, p_ids)
        full = p_ids + gen_ids
        seqs.append(full)
        print(f"  [{idx+1:2d}/{len(ON_POLICY_PROMPTS)}] prompt={len(p_ids)} gen={len(gen_ids)} total={len(full)}", flush=True)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait()

    # Also add real code chunks from this repo (disjoint from benchmark prompts)
    code_files = [
        "engines/blackwell_q4km/csrc/cpu_cold_moe.hpp",
        "engines/blackwell_q4km/csrc/engine_contracts.hpp",
        "engines/blackwell_q4km/tools/serve_q4km.py",
        "tests/test_cold_moe.cpp",
        "tests/test_release_gate.py",
    ]
    for cf in code_files:
        fp = Path(ROOT) / cf
        if fp.exists():
            ids = tok.encode(fp.read_text()).ids
            for off in range(0, len(ids), 1024):
                chunk = ids[off:off+1024]
                if len(chunk) >= 256:
                    seqs.append(chunk)

    tot_toks = sum(len(s) for s in seqs)
    print(f"[collect] Dumping {len(seqs)} sequences ({tot_toks} tokens) to {out_bin}...", flush=True)

    # Step 2: Single fast prefill pass with --dump-df-traces
    proc = start_engine(dump_path=out_bin)
    for idx, s in enumerate(seqs):
        send_gen(proc, "nospec", 1, s)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait()

    sz_mb = os.path.getsize(out_bin) / (1024 * 1024)
    print(f"[collect] DONE: {len(seqs)} seqs, {tot_toks} tokens, {sz_mb:.1f} MiB in {time.monotonic()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
