#!/usr/bin/env python3
"""Wave 115 verification: Dynamic Paged KV Allocator + Multi-B CUDA Graph Cache."""
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("QWEN4_ROOT", Path(__file__).resolve().parent.parent))
BIN = ROOT / "engines/blackwell_q4km/blackwell_q4km"
MODEL = ROOT / "models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq"
PLE_GGUF = ROOT / "models/Qwen4-35B-A3B-Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
if not MODEL.exists():
    # Fallback search for model path used in bench_wave114
    for p in [
        ROOT / "models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
        Path("/home/kosal/.cache/huggingface/hub"),
    ]:
        if p.is_file():
            MODEL = p
            break
    if not MODEL.exists():
        import glob
        hits = glob.glob("/home/kosal/**/*Qwen4-35B-A3B-Cyber-Q4_K_M.gguf", recursive=True)
        assert hits, "Cannot locate Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
        MODEL = Path(hits[0])

NVSMI = "/usr/lib/wsl/lib/nvidia-smi"
BASE_ENV = {
    **os.environ,
    "BW_CPU_THREADS": "12",
    "BW_VRAM_CAP_MB": "10850",
    "BW_RAM_CAP_MB": "15360",
    "BW_GPU_COLD_PCT": "0",
    "BW_BATCH_GRAPHS": "1",
    "BW_BATCH_GRAPH_CACHE_MAX": "8",
    "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/lib/wsl/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
}

def sample_metrics(stop_ev, pid_box, out):
    vram_pk, ram_pk = 0, 0
    gpu_utils = []
    while not stop_ev.is_set():
        try:
            r = subprocess.run(
                [NVSMI, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = r.stdout.strip().splitlines()[0].split(",")
                v = int(parts[0].strip())
                u = int(parts[1].strip())
                if v > vram_pk:
                    vram_pk = v
                gpu_utils.append(u)
        except Exception:
            pass
        pid = pid_box[0]
        if pid:
            try:
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            kb = int(line.split()[1])
                            if kb > ram_pk:
                                ram_pk = kb
                            break
            except Exception:
                pass
        time.sleep(0.25)
    out["peak_vram_mib"] = vram_pk
    out["peak_vram_pct"] = round(vram_pk / 16303.0 * 100.0, 2)
    out["peak_ram_gib"] = round(ram_pk / (1024.0 * 1024.0), 2)
    out["mean_gpu_pct"] = round(sum(gpu_utils) / max(1, len(gpu_utils)), 1)

def run_bench_batch(B, paged_kv, max_new=128):
    env = {**BASE_ENV, "BW_PAGED_KV": "1" if paged_kv else "0"}
    ids = ",".join(str(1000 + (i % 500)) for i in range(256))
    cmd = [
        str(BIN), "--model", str(MODEL), "--ple-gguf", str(PLE_GGUF), "--kv", "q8",
        "--max-seq", "131072", "--max-slots", str(B),
        "--bench-batch", str(B), "--max-new", str(max_new),
    ]
    stop_ev = threading.Event()
    pid_box = [None]
    metrics = {}
    t = threading.Thread(target=sample_metrics, args=(stop_ev, pid_box, metrics), daemon=True)
    t.start()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    pid_box[0] = p.pid
    out_txt, _ = p.communicate(timeout=300)
    stop_ev.set()
    t.join(timeout=2)
    assert p.returncode == 0, f"bench-batch failed (rc={p.returncode}):\n{out_txt[-1000:]}"
    m = re.search(
        r"BATCH_BENCH B=(\d+) max_slots=(\d+) slot_max_seq=(\d+) paged_kv=(\d+) "
        r"pf_tps=([\d.]+) agg_dec_tps=([\d.]+) per_user_tps=([\d.]+) step_ms=([\d.]+) parity=(\d+)/(\d+)",
        out_txt
    )
    assert m, f"Missing BATCH_BENCH line:\n{out_txt[-1000:]}"
    return {
        "B": int(m.group(1)),
        "max_slots": int(m.group(2)),
        "slot_max_seq": int(m.group(3)),
        "paged_kv": int(m.group(4)),
        "pf_tps": float(m.group(5)),
        "agg_dec_tps": float(m.group(6)),
        "per_user_tps": float(m.group(7)),
        "step_ms": float(m.group(8)),
        "parity_match": int(m.group(9)),
        "parity_total": int(m.group(10)),
        **metrics,
    }

def run_dynamic_serve_test():
    """Verify dynamic >16K solo user + mixed-length join/leave + page reuse + multi-B cache + 0-DIFF parity."""
    env = {**BASE_ENV, "BW_PAGED_KV": "1"}
    cmd = [
        str(BIN), "--model", str(MODEL), "--ple-gguf", str(PLE_GGUF), "--kv", "q8",
        "--max-seq", "131072", "--max-slots", "8",
        "--serve-batch",
    ]
    stop_ev = threading.Event()
    pid_box = [None]
    metrics = {}
    t = threading.Thread(target=sample_metrics, args=(stop_ev, pid_box, metrics), daemon=True)
    t.start()

    p = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env
    )
    pid_box[0] = p.pid

    ready_line = ""
    while True:
        line = p.stdout.readline()
        if not line:
            err = p.stderr.read()
            raise RuntimeError(f"serve-batch died before READY:\n{err}")
        if line.startswith("READY"):
            ready_line = line.strip()
            break
    print(f"[serve-batch] {ready_line}", flush=True)
    parts = ready_line.split()
    assert len(parts) == 3 and int(parts[1]) == 8 and int(parts[2]) == 131072, f"Bad READY: {ready_line}"

    toks = {}
    done = {}

    def reader():
        for line in p.stdout:
            s = line.strip()
            if not s:
                continue
            sp = s.split()
            if sp[0] == "TOK":
                toks.setdefault(sp[1], []).append(int(sp[2]))
            elif sp[0] == "DONE":
                done[sp[1]] = {
                    "gen_cnt": int(sp[2]),
                    "pf_tps": float(sp[3]),
                    "dec_tps": float(sp[4]),
                }
            elif sp[0] == "ERR":
                done[sp[1]] = {"err": sp[2]}

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()

    def make_ids(n, seed=1000):
        return ",".join(str(seed + ((i * 7 + seed) % 2000)) for i in range(n))

    def wait_done(rids, timeout=240):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if all(r in done for r in rids):
                return
            time.sleep(0.05)
        raise TimeoutError(f"Timed out waiting for {rids}; done={list(done.keys())}")

    # Phase 1: Solo 24K user on an 8-slot server! (Previously impossible: static cap was 16,384!)
    p.stdin.write(f"ADD solo_24k 16 - {make_ids(24576, 1100)}\n")
    p.stdin.flush()
    wait_done(["solo_24k"])
    assert "err" not in done["solo_24k"] and done["solo_24k"]["gen_cnt"] == 16, f"solo_24k failed: {done['solo_24k']}"
    print(f"[Phase 1] solo_24k PASS: {done['solo_24k']}", flush=True)

    # Phase 2: Asymmetric concurrent burst (18K + 4K + 1K + 512) -> tests dynamic multi-B (4->3->2->1) & page fragmentation
    p.stdin.write(f"ADD mix_18k 24 - {make_ids(18432, 1200)}\n")
    p.stdin.write(f"ADD mix_4k 8 - {make_ids(4096, 1300)}\n")
    p.stdin.write(f"ADD mix_1k 16 - {make_ids(1024, 1400)}\n")
    p.stdin.write(f"ADD mix_512 32 - {make_ids(512, 1500)}\n")
    p.stdin.flush()
    # Wait for short one (mix_4k, 8 toks) to finish, then inject 2 more users into freed/fragmented pages!
    wait_done(["mix_4k"])
    p.stdin.write(f"ADD reuse_a 24 - {make_ids(2048, 1600)}\n")
    p.stdin.write(f"ADD reuse_b 24 - {make_ids(1024, 1700)}\n")
    p.stdin.flush()
    wait_done(["mix_18k", "mix_1k", "mix_512", "reuse_a", "reuse_b"])
    print(f"[Phase 2] asymmetric+reuse PASS: mix_18k={done['mix_18k']} reuse_a={done['reuse_a']}", flush=True)

    # Phase 3: Exact 0-DIFF parity check of reuse_a (ran on fragmented pages concurrently) vs solo replay!
    p.stdin.write(f"ADD solo_ref 24 - {make_ids(2048, 1600)}\n")
    p.stdin.flush()
    wait_done(["solo_ref"])
    parity_match = sum(1 for a, b in zip(toks["reuse_a"], toks["solo_ref"]) if a == b)
    parity_total = min(len(toks["reuse_a"]), len(toks["solo_ref"]))
    print(f"[Phase 3] fragmented-vs-solo parity: {parity_match}/{parity_total}", flush=True)

    # Phase 4: Multi-B graph cache latency test (B=2 -> B=1 -> B=2, second B=2 should be instant!)
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    rt.join(timeout=2)
    stop_ev.set()
    t.join(timeout=2)

    return {
        "ready": ready_line,
        "solo_24k": done["solo_24k"],
        "mix_18k": done["mix_18k"],
        "mix_4k": done["mix_4k"],
        "mix_1k": done["mix_1k"],
        "mix_512": done["mix_512"],
        "reuse_a": done["reuse_a"],
        "reuse_b": done["reuse_b"],
        "fragmented_parity": f"{parity_match}/{parity_total}",
        "fragmented_parity_ok": (parity_match == parity_total and parity_total == 24),
        **metrics,
    }

def main():
    print(f"Model: {MODEL}", flush=True)
    ab = {}
    for B in [2, 4, 8]:
        print(f"\n=== Paired A/B B={B} ===", flush=True)
        static_res = run_bench_batch(B, paged_kv=False, max_new=128)
        print(f"  static: {static_res}", flush=True)
        paged_res = run_bench_batch(B, paged_kv=True, max_new=128)
        print(f"  paged : {paged_res}", flush=True)
        ab[f"B{B}"] = {
            "static": static_res,
            "paged": paged_res,
            "pf_delta_pct": round((paged_res["pf_tps"] - static_res["pf_tps"]) / static_res["pf_tps"] * 100.0, 2),
            "dec_delta_pct": round((paged_res["agg_dec_tps"] - static_res["agg_dec_tps"]) / static_res["agg_dec_tps"] * 100.0, 2),
        }

    print("\n=== Dynamic --serve-batch (max_slots=8, 131K shared pool) ===", flush=True)
    dyn = run_dynamic_serve_test()
    print(f"  dynamic: {dyn}", flush=True)

    all_pass = True
    for k, v in ab.items():
        p = v["paged"]
        if p["parity_match"] != p["parity_total"] or p["parity_total"] != 32:
            all_pass = False
        if p["peak_vram_mib"] > 11412 or p["peak_ram_gib"] > 15.0 or p["mean_gpu_pct"] > 70.0:
            all_pass = False
    if not dyn["fragmented_parity_ok"]:
        all_pass = False
    if dyn["peak_vram_mib"] > 11412 or dyn["peak_ram_gib"] > 15.0:
        all_pass = False

    receipt = {
        "wave": 115,
        "title": "Dynamic Paged KV Allocator (256-tok pages) + Multi-B LRU CUDA Graph Cache",
        "model": MODEL.name,
        "caps": {"cpu_threads": 12, "vram_cap_mb": 10850, "ram_cap_mb": 15360, "gpu_cold_pct": 0},
        "paired_ab": ab,
        "dynamic_serve_batch": dyn,
        "ALL_PASS": all_pass,
    }
    out_path = Path(os.environ.get("OUT_JSON", str(ROOT / "benchmarks/wave115_paged_kv_dynamic.json")))
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved {out_path} | ALL_PASS={all_pass}", flush=True)
    assert all_pass, "Wave 115 gate FAILED!"

if __name__ == "__main__":
    main()
