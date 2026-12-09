#!/usr/bin/env python3
"""
Benchmark Protocol v2 (persistent --serve-stdin, 0-reload, post-load storage I/O check,
3-trial median+IQR on short workloads, automated fidelity gates).
"""
import tempfile
import argparse, json, os, re, statistics, subprocess, time
from datetime import datetime, timezone
from tokenizers import Tokenizer

ROOT = "/home/kosal/qwen4-35b-a3b-rtx5070ti"
NSMI = "/usr/lib/wsl/lib/nvidia-smi"
TOKENIZER_PATH = f"{ROOT}/models/DFlash2/tokenizer-compat/tokenizer.json"

WORKLOADS = {
    "RUST_1K": ("short", 1024, False,
        "Write a complete, production-ready Rust module implementing a lock-free SPSC ring buffer "
        "with cache-line padding, acquire/release memory ordering, batch push/pop, and unit tests. Zero external deps."),
    "CODE_1K": ("short", 1024, False,
        "Write a self-contained C11 arena allocator and intrusive red-black tree with O(log n) insert/delete/range-scan "
        "and a deterministic stress-test main(). No third-party libraries."),
    "CODE_EDIT_1K": ("short", 1024, False,
        "Refactor this Python async HTTP pool to add HTTP/2 multiplexing, per-host circuit breakers, "
        "exponential backoff with jitter, and Prometheus metrics with full type annotations:\n\n"
        "```python\nimport asyncio, time\nclass Pool:\n    def __init__(self, max_conns=10):\n"
        "        self.max_conns = max_conns\n        self.conns = {}\n    async def request(self, host, path):\n"
        "        return await asyncio.sleep(0.01)\n```"),
    "VERBATIM_EDIT": ("short", 1024, False,
        "Reproduce the following 40-line C struct and config table verbatim, changing ONLY `MAX_SLOTS` from 64 to 128 "
        "and adding a `uint32_t crc32;` field to `Header`:\n\n```c\n#define MAX_SLOTS 64\n"
        + "\n".join(f"static const uint32_t TABLE_{i:02d} = 0x{(i*2654435761) & 0xffffffff:08x}u;" for i in range(36))
        + "\ntypedef struct { uint32_t magic; uint32_t flags; uint64_t ts; } Header;\n```"),
    "CYBER_AUDIT_1K": ("short", 1024, False,
        "Perform an authorized static security audit of a C Linux daemon parsing untrusted length-prefixed TLV frames "
        "over a UNIX socket. Detail top 5 memory-corruption classes, vulnerable vs hardened C snippets, and hardening flags."),
    "SUSTAINED_2K": ("sustained", 2048, False,
        "Implement a complete, heavily documented Rust B+Tree key-value storage engine with write-ahead logging, "
        "CRC32 page checksums, crash recovery, and range iterators. Output full compilable code."),
    "REASONING_4K": ("reasoning", 4096, True,
        "Solve rigorously with full step-by-step derivations: (1) Prove the optimal speculative verification depth T* "
        "for a heterogeneous GPU-VRAM + CPU-DDR5 MoE engine with Zipf miss rate p(T) and geometric acceptance alpha. "
        "(2) Derive the exact closed-form steady-state throughput and sensitivity to PCIe vs DDR5 bandwidth."),
    "TOOL_CALLING": ("tool", 512, False,
        "You have tools: read_file(path), run_cmd(cmd, timeout_s), patch_file(path, diff). "
        "Respond ONLY with a valid JSON object {\"tool_calls\": [{\"name\": ..., \"arguments\": {...}}]} "
        "containing exactly 3 tool calls to inspect `src/engine.cu`, run `pytest -q`, and patch a bounds check."),
    "SUSTAINED_16K": ("longgen", 16384, False,
        "Write an exhaustive, publication-grade systems engineering specification and complete Rust + CUDA implementation "
        "of a heterogeneous Blackwell MoE inference runtime (memory allocator, Q4_K block layout, async H2D scheduler, "
        "AVX-VNNI cold-expert worker pool, INT4 KV cache, DFlash2 verifier, HTTP server, and full test suite). Continue until complete."),
}

AGENTIC_TURNS = [
    "Inspect `csrc/engine.cu` (assume 2,400 LOC) and list the 3 highest-risk bounds bugs in KV cache indexing.",
    "Tool output: line 2108 checks `cur_pos + 8 < max_seq`, line 1185 allocates `max_seq` slots. Draft a minimal unified diff fixing CLI max_new clamping.",
    "Tool output: `nvcc` succeeded, `pytest` failed on `occ_112k_gen_16k` with pipe deadlock at 64 KB stdout. Diagnose root cause and write the exact Python fix.",
    "Tool output: all 10 tests pass. Write a concise 10-line release note summarizing the fixes.",
]

def gpu_now():
    out = subprocess.check_output(
        [NSMI, "--query-gpu=memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return int(float(out[0])), float(out[1]), int(float(out[2]))

def proc_io_rss(pid):
    rss, rd = 0.0, 0
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) / 1024.0; break
    for line in open(f"/proc/{pid}/io"):
        if line.startswith("read_bytes:"):
            rd = int(line.split()[1]); break
    return round(rss, 1), rd

def fmt_prompt(tok, user_msg, think=False):
    tail = "<think>\n" if think else "<think>\n</think>\n"
    return tok.encode(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{tail}").ids

def send_gen(proc, mode, max_new, ids):
    cmd = f"GEN {mode} {max_new} - " + ",".join(str(x) for x in ids) + "\n"
    proc.stdin.write(cmd); proc.stdin.flush()
    out_ids = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited unexpectedly")
        line = line.strip()
        if line.startswith("T "):
            out_ids.extend(int(x) for x in line.split()[1].split(",") if x)
        elif line.startswith("DONE "):
            parts = line.split()
            return {
                "gen_tokens": int(parts[1]),
                "pf_tps": float(parts[2]),
                "dec_tps": float(parts[3]),
                "avg_accept": float(parts[4]),
                "out_ids": out_ids,
            }
        elif line.startswith("ERR "):
            raise RuntimeError(line)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="dflash2")
    ap.add_argument("--vram-cap-mb", type=int, default=11800)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--select", default="all", help="Comma-separated workload names or 'all'")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    env = os.environ.copy()
    if args.vram_cap_mb > 0: env["BW_VRAM_CAP_MB"] = str(args.vram_cap_mb)
    env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        f"{ROOT}/engines/blackwell_q4km/blackwell_q4km",
        "--model", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq",
        "--ple-gguf", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        "--dflash", f"{ROOT}/models/DFlash2/dflash2_q4.q4iq",
        "--expert-profile", f"{ROOT}/engines/blackwell_q4km/profiles/expert_profile_q4ep.bin",
        "--max-seq", "131072", "--kv", "int4", "--serve-stdin",
    ]
    errf = tempfile.NamedTemporaryFile(mode="w+", prefix="bw_err_", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, env=env)
    while True:
        l = proc.stdout.readline()
        if not l:
            errf.flush(); errf.seek(0)
            raise RuntimeError("Engine failed before READY: " + errf.read())
        if l.strip() == "READY":
            break

    wanted = set(WORKLOADS.keys()) | {"AGENTIC_REAL"} if args.select == "all" else set(args.select.split(","))
    results = {
        "schema": "qwen4.protocol_v2.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "vram_cap_mb": args.vram_cap_mb,
        "frozen_ctx": 131072,
        "frozen_max_gen": 16384,
        "workloads": {},
    }
    try:
        for name, (cat, max_new, think, prompt) in WORKLOADS.items():
            if name not in wanted:
                continue
            n_tr = args.trials if cat == "short" else 1
            ids = fmt_prompt(tok, prompt, think=think)
            decs, pfs, accs = [], [], []
            rss0, rd0 = proc_io_rss(proc.pid)
            last_text = ""
            for _ in range(n_tr):
                r = send_gen(proc, args.mode, max_new, ids)
                decs.append(r["dec_tps"]); pfs.append(r["pf_tps"]); accs.append(r["avg_accept"])
                last_text = tok.decode(r["out_ids"])
            rss1, rd1 = proc_io_rss(proc.pid)
            vram, pwr, temp = gpu_now()
            gate = None
            if name == "TOOL_CALLING":
                try:
                    m = re.search(r"\{.*\}", last_text, re.S)
                    obj = json.loads(m.group(0)) if m else {}
                    gate = isinstance(obj.get("tool_calls"), list) and len(obj["tool_calls"]) == 3
                except Exception:
                    gate = False
            results["workloads"][name] = {
                "trials": n_tr,
                "prompt_tokens": len(ids),
                "max_new": max_new,
                "dec_tps_median": round(statistics.median(decs), 1),
                "dec_tps_trials": [round(x, 1) for x in decs],
                "pf_tps_median": round(statistics.median(pfs), 1),
                "avg_accept_median": round(statistics.median(accs), 2),
                "vram_mib": vram, "vram_pct": round(vram / 16303.0 * 100.0, 1), "rss_mib": rss1,
                "storage_read_delta_bytes": rd1 - rd0,
                "power_w": pwr, "temp_c": temp,
                "fidelity_gate": gate,
            }
            print(name, results["workloads"][name], flush=True)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)

        if "AGENTIC_REAL" in wanted:
            conv = ""
            turn_res = []
            _, rd0 = proc_io_rss(proc.pid)
            for ti, turn in enumerate(AGENTIC_TURNS):
                conv += f"<|im_start|>user\n{turn}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                ids = tok.encode(conv).ids
                r = send_gen(proc, args.mode, 512, ids)
                reply = tok.decode(r["out_ids"])
                conv += reply + "<|im_end|>\n"
                turn_res.append({"turn": ti + 1, "prompt_tokens": len(ids), "gen_tokens": r["gen_tokens"],
                                 "pf_tps": r["pf_tps"], "dec_tps": r["dec_tps"], "avg_accept": r["avg_accept"]})
            rss1, rd1 = proc_io_rss(proc.pid)
            vram, pwr, temp = gpu_now()
            results["workloads"]["AGENTIC_REAL"] = {
                "turns": turn_res, "vram_mib": vram, "rss_mib": rss1,
                "storage_read_delta_bytes": rd1 - rd0,
            }
            print("AGENTIC_REAL", results["workloads"]["AGENTIC_REAL"], flush=True)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
    finally:
        try:
            proc.stdin.write("QUIT\n"); proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

if __name__ == "__main__":
    main()
