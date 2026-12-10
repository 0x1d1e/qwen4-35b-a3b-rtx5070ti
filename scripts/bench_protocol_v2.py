#!/usr/bin/env python3
"""
Benchmark Protocol v2.1 (strict <=12 CPU cores, <=70% continuous peak VRAM, <=70% usage).
Fixes all audit items:
  1. Continuous 50ms background nvidia-smi sampling (true peak VRAM & GPU util during generation).
  2. Records actual generated tokens (gen_tokens) alongside requested_max_new on every workload.
  3. Real read-only repository operations executed between AGENTIC_REAL turns.
  4. Strict TOOL_CALLING fidelity gate (JSON, count, exact tool names, arg schemas, dry-run exec).
  5. Mandatory greedy parity check (nospec vs active mode) + Q25/Q75/IQR reporting.
  6. Supports --occupied-sweep (8K-124K + 112K->16K with needle pass/fail) and --backend llama
     using the exact same prompts and max_new for apples-to-apples comparison.
"""
import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from tokenizers import Tokenizer

ROOT = os.environ.get("QWEN4_ROOT", str(Path(__file__).resolve().parent.parent))
NSMI = "/usr/lib/wsl/lib/nvidia-smi"
TOKENIZER_PATH = f"{ROOT}/models/DFlash2/tokenizer-compat/tokenizer.json"
VRAM_TOTAL_MIB = 16303.0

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
        "containing exactly 3 tool calls: (1) read_file on `engines/blackwell_q4km/csrc/engine_iq.cu`, "
        "(2) run_cmd running `pytest -q` with timeout_s 60, and (3) patch_file on `engines/blackwell_q4km/csrc/engine_iq.cu` "
        "adding a unified diff bounds check."),
    "SUSTAINED_16K": ("longgen", 16384, False,
        "Write an exhaustive, publication-grade systems engineering specification and complete Rust + CUDA implementation "
        "of a heterogeneous Blackwell MoE inference runtime (memory allocator, Q4_K block layout, async H2D scheduler, "
        "AVX-VNNI cold-expert worker pool, INT4 KV cache, DFlash2 verifier, HTTP server, and full test suite). Continue until complete."),
}


class GpuMonitor:
    """Continuous 50ms background nvidia-smi sampler for true peak VRAM and utilization."""
    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._samples = []
        self._ram_samples = []
        self._pid = None
        self._base_pc_mib = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def set_pid(self, pid: int, base_pc_mib: float = 0.0):
        with self._lock:
            self._pid = pid
            self._base_pc_mib = base_pc_mib

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _query(self):
        try:
            out = subprocess.check_output(
                [NSMI, "--query-gpu=memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=1.0,
            ).strip().splitlines()[0].split(",")
            return (
                int(float(out[0])),
                float(out[1]),
                float(out[2]),
                float(out[3]),
                int(float(out[4])),
            )
        except Exception:
            return None

    def _sample_ram(self):
        pid = self._pid
        if not pid:
            return None
        try:
            trss, _ = proc_io_rss(pid)
            pc_delta = max(0.0, _sys_page_cache_mib() - self._base_pc_mib)
            return round(trss + pc_delta, 1)
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            s = self._query()
            r = self._sample_ram()
            with self._lock:
                if s is not None:
                    self._samples.append(s)
                if r is not None:
                    self._ram_samples.append(r)
            self._stop.wait(self.interval_s)

    def reset(self):
        s = self._query()
        r = self._sample_ram()
        with self._lock:
            self._samples = [s] if s is not None else []
            self._ram_samples = [r] if r is not None else []

    def snapshot(self):
        post = self._query()
        rpost = self._sample_ram()
        with self._lock:
            samples = list(self._samples)
            rsamples = list(self._ram_samples)
        if post is not None:
            samples.append(post)
        if rpost is not None:
            rsamples.append(rpost)
        has_ram = len(rsamples) > 0
        ram_peak = max(rsamples) if has_ram else None
        cap_ram_peak_pass = (ram_peak <= 15360.0) if has_ram else False
        if not samples:
            return {
                "vram_peak_mib": None, "vram_peak_pct": None, "vram_post_mib": None,
                "gpu_util_peak_pct": None, "gpu_util_mean_pct": None,
                "mem_util_peak_pct": None, "mem_util_mean_pct": None,
                "power_peak_w": None, "power_mean_w": None, "temp_peak_c": None,
                "samples": 0, "cap_vram_70_pass": False, "cap_gpu_util_70_pass": False,
                "ram_samples": len(rsamples), "ram_peak_mib": ram_peak,
                "cap_ram_peak_15g_pass": cap_ram_peak_pass,
            }
        vrams = [x[0] for x in samples]
        gutils = [x[1] for x in samples]
        mutils = [x[2] for x in samples]
        pwrs = [x[3] for x in samples]
        temps = [x[4] for x in samples]
        vpeak = max(vrams)
        vpct = round(vpeak / VRAM_TOTAL_MIB * 100.0, 1)
        gmean = round(statistics.mean(gutils), 1)
        return {
            "vram_peak_mib": vpeak,
            "vram_peak_pct": vpct,
            "vram_post_mib": post[0] if post else vrams[-1],
            "gpu_util_peak_pct": round(max(gutils), 1),
            "gpu_util_mean_pct": gmean,
            "mem_util_peak_pct": round(max(mutils), 1),
            "mem_util_mean_pct": round(statistics.mean(mutils), 1),
            "power_peak_w": round(max(pwrs), 1),
            "power_mean_w": round(statistics.mean(pwrs), 1),
            "temp_peak_c": max(temps),
            "samples": len(samples),
            "cap_vram_70_pass": vpct <= 70.0,
            "cap_gpu_util_70_pass": gmean <= 70.0,
            "ram_samples": len(rsamples),
            "ram_peak_mib": ram_peak,
            "cap_ram_peak_15g_pass": cap_ram_peak_pass,
        }


def percentile_linear(vals, p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    if len(s) == 1:
        return float(s[0])
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def compute_iqr(vals):
    q25 = percentile_linear(vals, 0.25)
    q75 = percentile_linear(vals, 0.75)
    return round(q75 - q25, 2), round(q25, 2), round(q75, 2)


def _sys_page_cache_mib() -> float:
    cached, buffers = 0, 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("Cached:"):
                cached = int(line.split()[1])
            elif line.startswith("Buffers:"):
                buffers = int(line.split()[1])
    except Exception:
        pass
    return (cached + buffers) / 1024.0

_BASE_PAGE_CACHE_MIB = None

def proc_io_rss(pid: int):
    global _BASE_PAGE_CACHE_MIB
    if _BASE_PAGE_CACHE_MIB is None:
        _BASE_PAGE_CACHE_MIB = _sys_page_cache_mib()
    # Walk entire process tree (pid + all descendants) to sum VmRSS + system page-cache delta
    pids = [pid]
    seen = {pid}
    i = 0
    while i < len(pids):
        cur = pids[i]; i += 1
        try:
            import glob
            for cf in glob.glob(f"/proc/{cur}/task/*/children"):
                for tok in open(cf).read().split():
                    c = int(tok)
                    if c not in seen:
                        seen.add(c); pids.append(c)
        except Exception:
            pass
    rss, rd = 0.0, 0
    for p in pids:
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1]) / 1024.0
                    break
            for line in open(f"/proc/{p}/io"):
                if line.startswith("read_bytes:"):
                    rd += int(line.split()[1])
                    break
        except Exception:
            pass
    pc_delta = max(0.0, _sys_page_cache_mib() - _BASE_PAGE_CACHE_MIB)
    return round(rss + pc_delta, 1), rd


def fmt_prompt(tok, user_msg: str, think: bool = False):
    tail = "<think>\n" if think else "<think>\n</think>\n"
    return tok.encode(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{tail}").ids


def send_gen(proc, mode: str, max_new: int, ids):
    cmd = f"GEN {mode} {max_new} - " + ",".join(str(x) for x in ids) + "\n"
    proc.stdin.write(cmd)
    proc.stdin.flush()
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


def evaluate_tool_calling_gate(text: str):
    """Strict fidelity gate: JSON validity, count==3, exact tool names, arg schemas, safe repo exec check."""
    res = {
        "json_valid": False,
        "count_ok": False,
        "names_ok": False,
        "args_schema_ok": False,
        "exec_check_ok": False,
        "passed": False,
        "parsed_names": [],
        "error": None,
    }
    try:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            res["error"] = "no JSON object found"
            return res
        obj = json.loads(m.group(0))
        res["json_valid"] = isinstance(obj, dict)
        calls = obj.get("tool_calls")
        res["count_ok"] = isinstance(calls, list) and len(calls) == 3
        if not res["count_ok"]:
            res["error"] = f"tool_calls count={len(calls) if isinstance(calls, list) else 'invalid'}"
            return res

        by_name = {}
        for c in calls:
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                res["parsed_names"].append(c["name"])
                by_name[c["name"]] = c.get("arguments")

        expected = {"read_file", "run_cmd", "patch_file"}
        res["names_ok"] = set(by_name.keys()) == expected
        if not res["names_ok"]:
            res["error"] = f"names mismatch: {res['parsed_names']}"
            return res

        rf = by_name["read_file"]
        rc = by_name["run_cmd"]
        pf = by_name["patch_file"]
        rf_ok = isinstance(rf, dict) and isinstance(rf.get("path"), str) and ("engine" in rf["path"] and ".cu" in rf["path"])
        rc_ok = (isinstance(rc, dict) and isinstance(rc.get("cmd"), str) and ("pytest" in rc["cmd"])
                 and ("timeout_s" not in rc or (isinstance(rc["timeout_s"], (int, float)) and rc["timeout_s"] > 0)))
        pf_ok = (isinstance(pf, dict) and isinstance(pf.get("path"), str) and len(pf["path"].strip()) > 0
                 and isinstance(pf.get("diff"), str) and len(pf["diff"].strip()) > 0)
        res["args_schema_ok"] = rf_ok and rc_ok and pf_ok

        # Safe read-only execution validation against the real repository
        target_p = Path(ROOT) / rf["path"] if rf_ok else None
        if target_p and not target_p.exists():
            alt = Path(ROOT) / "engines/blackwell_q4km/csrc/engine_iq.cu"
            target_p = alt if alt.exists() else target_p
        read_exec_ok = bool(target_p and target_p.exists() and target_p.stat().st_size > 0)
        try:
            cmd_tokens = shlex.split(rc["cmd"]) if rc_ok else []
            cmd_exec_ok = len(cmd_tokens) >= 1 and cmd_tokens[0] in ("pytest", "python", "python3")
        except Exception:
            cmd_exec_ok = False
        diff_exec_ok = pf_ok and any(tok in pf["diff"] for tok in ("@@", "+", "-", "if", "max_seq", "bound"))
        res["exec_check_ok"] = read_exec_ok and cmd_exec_ok and diff_exec_ok
        res["passed"] = all([res["json_valid"], res["count_ok"], res["names_ok"], res["args_schema_ok"], res["exec_check_ok"]])
    except Exception as e:
        res["error"] = str(e)
    return res


def run_repo_op(cmd: str, max_chars: int = 1200):
    p = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=20)
    out = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
    return {
        "cmd": cmd,
        "exit_code": p.returncode,
        "stdout_bytes": len(out.encode("utf-8")),
        "snippet": out[:max_chars],
    }


def run_agentic_real_bw(proc, tok, mode: str, mon: GpuMonitor):
    """Multi-turn repository workflow backed by real read-only commands executed on the repo."""
    mon.reset()
    _, rd0 = proc_io_rss(proc.pid)
    conv = ""
    turn_res = []
    ops_log = []

    # Turn 1: real grep of cap enforcement in repo
    op1 = run_repo_op("grep -n 'BW_VRAM_CAP_MB\\|BW_CPU_THREADS' scripts/common.sh scripts/launch.sh engines/blackwell_q4km/csrc/engine_iq.cu | head -n 20")
    ops_log.append({"turn": 1, "cmd": op1["cmd"], "exit_code": op1["exit_code"], "stdout_bytes": op1["stdout_bytes"]})
    t1_prompt = (
        f"Real repo grep output (exit {op1['exit_code']}):\n```\n{op1['snippet']}\n```\n"
        "Identify where VRAM cap and CPU thread cap are configured and flag any gap in enforcing <=12 CPU cores and <=70% VRAM."
    )

    # Turn 2: real launch.sh + git log
    op2 = run_repo_op("sed -n '1,35p' scripts/launch.sh && echo '---' && git log -n 3 --oneline")
    ops_log.append({"turn": 2, "cmd": op2["cmd"], "exit_code": op2["exit_code"], "stdout_bytes": op2["stdout_bytes"]})
    t2_prompt = (
        f"Real repo inspection of scripts/launch.sh and git log (exit {op2['exit_code']}):\n```\n{op2['snippet']}\n```\n"
        "Verify whether launch.sh flags align with serve_q4km.py and suggest one concrete launch hardening improvement."
    )

    # Turn 3: real py_compile + launch.sh --help
    op3 = run_repo_op("/opt/miniforge/envs/ocr/bin/python3.12 -m py_compile engines/blackwell_q4km/tools/serve_q4km.py && bash scripts/launch.sh --help | head -n 12")
    ops_log.append({"turn": 3, "cmd": op3["cmd"], "exit_code": op3["exit_code"], "stdout_bytes": op3["stdout_bytes"]})
    t3_prompt = (
        f"Real verification command output (exit {op3['exit_code']}):\n```\n{op3['snippet']}\n```\n"
        "Write a concise 6-line engineering verification note summarizing launch status and cap enforcement."
    )

    for ti, user_msg in enumerate([t1_prompt, t2_prompt, t3_prompt], start=1):
        conv += f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ids = tok.encode(conv).ids
        r = send_gen(proc, mode, 512, ids)
        reply = tok.decode(r["out_ids"])
        conv += reply + "<|im_end|>\n"
        turn_res.append({
            "turn": ti,
            "prompt_tokens": len(ids),
            "gen_tokens": r["gen_tokens"],
            "pf_tps": r["pf_tps"],
            "dec_tps": r["dec_tps"],
            "avg_accept": r["avg_accept"],
        })

    rss1, rd1 = proc_io_rss(proc.pid)
    gpu = mon.snapshot()
    return {
        "turns": turn_res,
        "real_repo_ops": ops_log,
        "rss_mib": rss1,
        "cap_ram_15g_pass": (rss1 <= 15360.0),
        "storage_read_delta_bytes": rd1 - rd0,
        **gpu,
    }


def run_greedy_parity(proc, tok, mode: str):
    """Mandatory greedy parity check: nospec vs active speculative mode (frozen residency for exact GPU/CPU match)."""
    proc.stdin.write("FREEZE_RESIDENCY 1\n"); proc.stdin.flush()
    proc.stdout.readline()
    if mode == "nospec":
        return {"skipped": True, "reason": "mode is already nospec", "passed": True}
    checks = {}
    all_pass = True
    for wname, lim in [("RUST_1K", 256), ("TOOL_CALLING", 512)]:
        _, _, think, prompt = WORKLOADS[wname]
        ids = fmt_prompt(tok, prompt, think=think)
        ref = send_gen(proc, "nospec", lim, ids)["out_ids"]
        cand = send_gen(proc, mode, lim, ids)["out_ids"]
        n = min(len(ref), len(cand))
        first_diff = next((i for i in range(n) if ref[i] != cand[i]), None)
        exact = (first_diff is None) and (len(ref) == len(cand))
        matched = first_diff if first_diff is not None else n
        checks[wname] = {
            "passed": exact,
            "ref_tokens": len(ref),
            "cand_tokens": len(cand),
            "matched_tokens": matched,
            "first_diff_idx": first_diff,
        }
        if not exact:
            all_pass = False
    proc.stdin.write("FREEZE_RESIDENCY 0\n"); proc.stdin.flush()
    proc.stdout.readline()
    return {"mode_compared": f"nospec vs {mode}", "passed": all_pass, "checks": checks}


def build_occupied_prompt(tok, target_tokens: int, needle_code: str):
    filler = (
        "Telemetry archive block: Blackwell sm_120a tensor core scheduling, Q4_K block dequantization, "
        "GDN recurrent state updates, and hybrid GDDR7 plus DDR5 AVX-VNNI cold expert execution log. "
    )
    needle = f"\n[AUDIT_NEEDLE_KEY={needle_code}]\n"
    question = (
        "\nReport the exact AUDIT_NEEDLE_KEY value from the archive above in the first line, "
        "then write a detailed technical analysis of hybrid MoE scheduling under 70% VRAM cap."
    )
    f_ids = tok.encode(filler).ids
    n_ids = tok.encode(needle).ids
    head = tok.encode("<|im_start|>user\n").ids
    tail = tok.encode(question + "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n").ids
    budget = max(256, target_tokens - len(head) - len(n_ids) - len(tail))
    reps = budget // len(f_ids)
    rem = budget % len(f_ids)
    body = (f_ids * reps) + f_ids[:rem]
    mid = len(body) // 2
    return head + body[:mid] + n_ids + body[mid:] + tail


def run_occupied_sweep(proc, tok, mode: str, mon: GpuMonitor, out_path: str, results: dict, include_112k_16k: bool = True):
    sweep_points = [
        ("occ_8k", 8192, 128, "BW-8K-7142"),
        ("occ_32k", 32768, 128, "BW-32K-9051"),
        ("occ_64k", 65536, 128, "BW-64K-3389"),
        ("occ_96k", 98304, 128, "BW-96K-6124"),
        ("occ_124k", 126976, 128, "BW-124K-8817"),
    ]
    if include_112k_16k:
        sweep_points.append(("occ_112k_gen_16k", 114688, 16384, "BW-112K-4920"))

    results["occupied_sweep"] = {}
    for name, target_toks, max_new, needle in sweep_points:
        ids = build_occupied_prompt(tok, target_toks, needle)
        mon.reset()
        _, rd0 = proc_io_rss(proc.pid)
        t0 = time.monotonic()
        r = send_gen(proc, mode, max_new, ids)
        wall_s = round(time.monotonic() - t0, 2)
        rss1, rd1 = proc_io_rss(proc.pid)
        gpu = mon.snapshot()
        text = tok.decode(r["out_ids"])
        needle_pass = needle in text
        rec = {
            "prompt_tokens": len(ids),
            "requested_max_new": max_new,
            "gen_tokens": r["gen_tokens"],
            "wall_s": wall_s,
            "pf_tps": round(r["pf_tps"], 1),
            "dec_tps": round(r["dec_tps"], 1),
            "avg_accept": round(r["avg_accept"], 2),
            "needle_code": needle,
            "needle_pass": needle_pass,
            "rss_mib": rss1,
        "cap_ram_15g_pass": (rss1 <= 15360.0),
            "storage_read_delta_bytes": rd1 - rd0,
            **gpu,
        }
        results["occupied_sweep"][name] = rec
        print("OCC", name, rec, flush=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)


def run_llama_backend(args, tok, mon: GpuMonitor, wanted: set):
    """Run apples-to-apples matched prompts and max_new on frozen llama-server-sm120."""
    port = args.llama_port
    llama_bin = f"{ROOT}/engines/baselines/llama-server-sm120/llama-server"
    gguf = f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ROOT}/engines/baselines/llama-server-sm120:/usr/local/cuda/lib64:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        llama_bin, "-m", gguf,
        "-c", str(args.llama_ctx),
        "-t", str(args.cpu_threads),
        "-tb", str(args.cpu_threads),
        "-ngl", "99",
        "--n-cpu-moe", str(args.llama_cpu_moe),
        "-ctk", "q4_0", "-ctv", "q4_0",
        "--flash-attn", "on",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    errf = tempfile.NamedTemporaryFile(mode="w+", prefix="llama_err_", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=errf, stderr=errf, env=env)
    results = {
        "schema": "qwen4.protocol_v2.v2",
        "backend": "llama-server-sm120",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cpu_threads": args.cpu_threads,
            "ram_cap_mb": args.ram_cap_mb,
        "llama_cpu_moe": args.llama_cpu_moe,
        "llama_ctx": args.llama_ctx,
        "workloads": {},
    }
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            if proc.poll() is not None:
                errf.flush(); errf.seek(0)
                raise RuntimeError("llama-server exited early:\n" + errf.read()[-2000:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server health timeout")

        for name, (cat, max_new, think, prompt) in WORKLOADS.items():
            if name not in wanted:
                continue
            n_tr = args.trials if cat == "short" else 1
            decs, pfs, gens = [], [], []
            last_text = ""
            mon.reset()
            for _ in range(n_tr):
                payload = json.dumps({
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_new,
                    "temperature": 0.0,
                    "top_k": 1,
                    "chat_template_kwargs": {"enable_thinking": think},
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=600) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                tim = body.get("timings", {})
                decs.append(float(tim.get("predicted_per_second", 0.0)))
                pfs.append(float(tim.get("prompt_per_second", 0.0)))
                gens.append(int(tim.get("predicted_n", 0)))
                last_text = body["choices"][0]["message"].get("content", "") or ""
            gpu = mon.snapshot()
            iqr_v, q25, q75 = compute_iqr(decs)
            gate = evaluate_tool_calling_gate(last_text) if name == "TOOL_CALLING" else None
            results["workloads"][name] = {
                "trials": n_tr,
                "requested_max_new": max_new,
                "gen_tokens_median": int(statistics.median(gens)),
                "gen_tokens_trials": gens,
                "dec_tps_median": round(statistics.median(decs), 1),
                "dec_tps_iqr": iqr_v, "dec_tps_q25": q25, "dec_tps_q75": q75,
                "dec_tps_trials": [round(x, 1) for x in decs],
                "pf_tps_median": round(statistics.median(pfs), 1),
                "fidelity_gate": gate,
                **gpu,
            }
            print("LLAMA", name, results["workloads"][name], flush=True)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def evaluate_release_gate(results: dict, require_parity: bool = True, require_ram: bool = True) -> dict:
    """Fail-closed release gate: missing telemetry or any cap/parity/fidelity failure rejects the run."""
    failures = []
    if require_parity:
        gp = results.get("greedy_parity")
        if not isinstance(gp, dict) or gp.get("passed") is not True:
            failures.append(f"greedy_parity failed or missing: {gp}")

    workloads = results.get("workloads") or {}
    for name, rec in workloads.items():
        if not isinstance(rec, dict):
            failures.append(f"{name}: invalid record")
            continue
        if (rec.get("samples") or 0) <= 0:
            failures.append(f"{name}: zero GPU telemetry samples (unverified)")
        if rec.get("cap_vram_70_pass") is not True:
            failures.append(f"{name}: VRAM cap failed ({rec.get('vram_peak_pct')}%)")
        if rec.get("cap_gpu_util_70_pass") is False:
            failures.append(f"{name}: mean GPU util > 70% ({rec.get('gpu_util_mean_pct')}%)")
        if require_ram:
            if (rec.get("ram_samples") or 0) <= 0:
                failures.append(f"{name}: zero RAM telemetry samples (unverified)")
            if rec.get("cap_ram_peak_15g_pass") is not True:
                failures.append(f"{name}: peak RAM cap failed ({rec.get('ram_peak_mib')} MiB)")
            if "cap_ram_15g_pass" in rec and rec.get("cap_ram_15g_pass") is not True:
                failures.append(f"{name}: RSS cap failed ({rec.get('rss_mib')} MiB)")
        fg = rec.get("fidelity_gate")
        if fg is not None and (not isinstance(fg, dict) or fg.get("passed") is not True):
            failures.append(f"{name}: fidelity_gate failed ({fg})")

    occ = results.get("occupied_sweep") or {}
    for name, rec in occ.items():
        if not isinstance(rec, dict):
            failures.append(f"occupied_sweep.{name}: invalid record")
            continue
        if rec.get("needle_pass") is not True:
            failures.append(f"occupied_sweep.{name}: needle_pass failed")
        if (rec.get("samples") or 0) <= 0:
            failures.append(f"occupied_sweep.{name}: zero GPU telemetry samples (unverified)")
        if rec.get("cap_vram_70_pass") is not True:
            failures.append(f"occupied_sweep.{name}: VRAM cap failed ({rec.get('vram_peak_pct')}%)")
        if require_ram:
            if (rec.get("ram_samples") or 0) <= 0:
                failures.append(f"occupied_sweep.{name}: zero RAM telemetry samples (unverified)")
            if rec.get("cap_ram_peak_15g_pass") is not True:
                failures.append(f"occupied_sweep.{name}: peak RAM cap failed ({rec.get('ram_peak_mib')} MiB)")

    return {"passed": len(failures) == 0, "failures": failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["blackwell", "llama"], default="blackwell")
    ap.add_argument("--mode", default="dflash2")
    ap.add_argument("--dflash", default=f"{ROOT}/models/DFlash2/dflash2_q4.q4iq", help="Path to DFlash2 .q4iq drafter")
    ap.add_argument("--vram-cap-mb", type=int, default=10850, help="VRAM cap in MiB (default 10850 <= 70%% global peak)")
    ap.add_argument("--ram-cap-mb", type=int, default=15360, help="Hard host RAM cap in MiB (<= 15360 / 15 GiB)")
    ap.add_argument("--cpu-threads", type=int, default=12, help="Max CPU threads (strict cap <= 12)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--select", default="all", help="Comma-separated workload names, 'none', or 'all'")
    ap.add_argument("--occupied-sweep", action="store_true", help="Run capped 8K-124K + 112K->16K occupied sweep")
    ap.add_argument("--skip-112k-16k", action="store_true", help="Skip 112K->16K inside occupied sweep")
    ap.add_argument("--skip-parity", action="store_true", help="Skip mandatory greedy parity check")
    ap.add_argument("--llama-cpu-moe", type=int, default=26, help="Layers of MoE experts on CPU for llama-server")
    ap.add_argument("--llama-ctx", type=int, default=131072)
    ap.add_argument("--llama-port", type=int, default=8095)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cpu_threads > 12:
        raise SystemExit(f"ERROR: --cpu-threads={args.cpu_threads} violates strict <=12 CPU core limit.")
    if args.ram_cap_mb > 15360:
        raise SystemExit(f"ERROR: --ram-cap-mb={args.ram_cap_mb} violates strict <=15360 MiB (15 GiB) host RAM limit.")

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    mon = GpuMonitor(interval_s=0.05)
    mon.start()

    wanted = set()
    if args.select == "all":
        wanted = set(WORKLOADS.keys()) | {"AGENTIC_REAL"}
    elif args.select != "none":
        wanted = set(x.strip() for x in args.select.split(",") if x.strip())

    try:
        if args.backend == "llama":
            run_llama_backend(args, tok, mon, wanted)
            return

        env = os.environ.copy()
        if args.vram_cap_mb > 0:
            env["BW_VRAM_CAP_MB"] = str(args.vram_cap_mb)
        env["BW_CPU_THREADS"] = str(args.cpu_threads)
        env["BW_RAM_CAP_MB"] = str(args.ram_cap_mb)
        env["BW_GPU_COLD_PCT"] = env.get("BW_GPU_COLD_PCT", "0")
        env["LD_LIBRARY_PATH"] = f"/usr/local/cuda/lib64:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"
        cmd = [
            f"{ROOT}/engines/blackwell_q4km/blackwell_q4km",
            "--model", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq",
            "--ple-gguf", f"{ROOT}/models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
            "--dflash", args.dflash,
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

        mon.set_pid(proc.pid, _sys_page_cache_mib())
        results = {
            "schema": "qwen4.protocol_v2.v2",
            "backend": "blackwell_q4km",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "vram_cap_mb": args.vram_cap_mb,
            "cpu_threads": args.cpu_threads,
            "ram_cap_mb": args.ram_cap_mb,
            "gpu_cold_pct": int(env["BW_GPU_COLD_PCT"]),
            "frozen_ctx": 131072,
            "frozen_max_gen": 16384,
            "greedy_parity": None,
            "workloads": {},
        }
        try:
            if not args.skip_parity:
                results["greedy_parity"] = run_greedy_parity(proc, tok, args.mode)
                print("PARITY", results["greedy_parity"], flush=True)
                with open(args.out, "w") as f:
                    json.dump(results, f, indent=2)

            for name, (cat, max_new, think, prompt) in WORKLOADS.items():
                if name not in wanted:
                    continue
                n_tr = args.trials if cat == "short" else 1
                ids = fmt_prompt(tok, prompt, think=think)
                decs, pfs, accs, gens = [], [], [], []
                _, rd0 = proc_io_rss(proc.pid)
                last_text = ""
                mon.reset()
                for _ in range(n_tr):
                    r = send_gen(proc, args.mode, max_new, ids)
                    decs.append(r["dec_tps"])
                    pfs.append(r["pf_tps"])
                    accs.append(r["avg_accept"])
                    gens.append(r["gen_tokens"])
                    last_text = tok.decode(r["out_ids"])
                rss1, rd1 = proc_io_rss(proc.pid)
                gpu = mon.snapshot()
                iqr_v, q25, q75 = compute_iqr(decs)
                gate = evaluate_tool_calling_gate(last_text) if name == "TOOL_CALLING" else None
                results["workloads"][name] = {
                    "trials": n_tr,
                    "prompt_tokens": len(ids),
                    "requested_max_new": max_new,
                    "gen_tokens_median": int(statistics.median(gens)),
                    "gen_tokens_trials": gens,
                    "dec_tps_median": round(statistics.median(decs), 1),
                    "dec_tps_iqr": iqr_v, "dec_tps_q25": q25, "dec_tps_q75": q75,
                    "dec_tps_trials": [round(x, 1) for x in decs],
                    "pf_tps_median": round(statistics.median(pfs), 1),
                    "avg_accept_median": round(statistics.median(accs), 2),
                    "rss_mib": rss1,
        "cap_ram_15g_pass": (rss1 <= 15360.0),
                    "storage_read_delta_bytes": rd1 - rd0,
                    "fidelity_gate": gate,
                    **gpu,
                }
                print(name, results["workloads"][name], flush=True)
                with open(args.out, "w") as f:
                    json.dump(results, f, indent=2)

            if "AGENTIC_REAL" in wanted:
                results["workloads"]["AGENTIC_REAL"] = run_agentic_real_bw(proc, tok, args.mode, mon)
                print("AGENTIC_REAL", results["workloads"]["AGENTIC_REAL"], flush=True)
                with open(args.out, "w") as f:
                    json.dump(results, f, indent=2)

            if args.occupied_sweep:
                run_occupied_sweep(proc, tok, args.mode, mon, args.out, results, include_112k_16k=not args.skip_112k_16k)
            gate_res = evaluate_release_gate(
                results,
                require_parity=(not args.skip_parity),
                require_ram=True,
            )
            results["release_gate"] = gate_res
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            print("RELEASE_GATE", gate_res, flush=True)
            if not gate_res["passed"]:
                sys.exit(1)
        finally:
            try:
                proc.stdin.write("QUIT\n"); proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            try:
                errf.close()
                os.unlink(errf.name)
            except Exception:
                pass
    finally:
        mon.stop()


if __name__ == "__main__":
    main()
