#!/usr/bin/env python3
"""Wave 51 — Adaptive Speculation (dflash2 vs hybrid-copy >=8-gram verbatim).

Measures 5-trial median/IQR for BOTH dflash2 and hybrid-copy in a single 128K
qwen4_fast_iq session across non-verbatim coding (rust_1k, code_edit_1k,
sustained_2k) and verbatim file-edit (verbatim_edit_1k), with 256-token exact
greedy parity gates for both speculative modes against nospec.
"""
import argparse, hashlib, json, os, statistics, subprocess, time
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engines/qwen4_fast/qwen4_fast_iq"
MODEL = ROOT / "models/qwen4_fast/sub10g.q4iq"
PLE = ROOT / "models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
DFLASH = ROOT / "models/qwen4_fast/dflash2_q8.q4iq"
TOK_PATH = ROOT / "models/qwen4_fast/tokenizer-compat/tokenizer.json"
NSMI = "/usr/lib/wsl/lib/nvidia-smi"

import sys
sys.path.insert(0, str(ROOT / "scripts"))
from bench_wave import CANONICAL_PROMPTS

VERBATIM_SOURCE = """```rust
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackpressurePolicy {
    DropOldest,
    DropNewest,
    BlockWithTimeout(Duration),
}

#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    pub capacity: usize,
    pub flush_interval_ms: u64,
    pub policy: BackpressurePolicy,
    pub service_name: String,
    pub enable_histograms: bool,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            capacity: 4096,
            flush_interval_ms: 1000,
            policy: BackpressurePolicy::DropOldest,
            service_name: String::from("qwen4-inference"),
            enable_histograms: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MetricSample {
    pub timestamp_ns: u64,
    pub decode_tps: f64,
    pub ttft_ms: f64,
    pub accepted_tokens: u32,
    pub vram_mib: u32,
}

pub struct AtomicCounters {
    pub total_requests: AtomicU64,
    pub dropped_samples: AtomicU64,
    pub total_tokens: AtomicU64,
    pub active_streams: AtomicUsize,
}

impl AtomicCounters {
    pub fn new() -> Self {
        Self {
            total_requests: AtomicU64::new(0),
            dropped_samples: AtomicU64::new(0),
            total_tokens: AtomicU64::new(0),
            active_streams: AtomicUsize::new(0),
        }
    }

    pub fn record_request(&self, tokens: u64) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_tokens.fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn record_drop(&self) {
        self.dropped_samples.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (u64, u64, u64, usize) {
        (
            self.total_requests.load(Ordering::Acquire),
            self.dropped_samples.load(Ordering::Acquire),
            self.total_tokens.load(Ordering::Acquire),
            self.active_streams.load(Ordering::Acquire),
        )
    }
}

pub struct RingBufferCollector {
    config: TelemetryConfig,
    counters: AtomicCounters,
    samples: Vec<MetricSample>,
    head: usize,
    started_at: Instant,
}

impl RingBufferCollector {
    pub fn new(config: TelemetryConfig) -> Self {
        let cap = config.capacity.max(16);
        Self {
            config,
            counters: AtomicCounters::new(),
            samples: Vec::with_capacity(cap),
            head: 0,
            started_at: Instant::now(),
        }
    }

    pub fn push(&mut self, sample: MetricSample) -> bool {
        self.counters.record_request(sample.accepted_tokens as u64);
        if self.samples.len() < self.config.capacity {
            self.samples.push(sample);
            return true;
        }
        match self.config.policy {
            BackpressurePolicy::DropOldest => {
                self.samples[self.head] = sample;
                self.head = (self.head + 1) % self.config.capacity;
                self.counters.record_drop();
                true
            }
            BackpressurePolicy::DropNewest => {
                self.counters.record_drop();
                false
            }
            BackpressurePolicy::BlockWithTimeout(_) => {
                self.samples[self.head] = sample;
                self.head = (self.head + 1) % self.config.capacity;
                true
            }
        }
    }

    pub fn uptime_ms(&self) -> u128 {
        self.started_at.elapsed().as_millis()
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}
```"""

VERBATIM_PROMPT = (
    "Return the COMPLETE updated Rust file below verbatim with only TWO targeted changes:\n"
    "1. Rename `flush_interval_ms` to `export_interval_ms` everywhere.\n"
    "2. Add a `pub fn clear(&mut self)` method on `RingBufferCollector` that clears `samples` and resets `head` to 0.\n"
    "Keep every other struct, impl, comment, and line identical. Output only the complete Rust code block.\n\n"
    + VERBATIM_SOURCE
)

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
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK_PATH))
    def enc(ptxt):
        return tok.encode(f"<|im_start|>user\n{ptxt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids

    prompts = {
        "rust_1k": CANONICAL_PROMPTS["rust_1k"],
        "code_edit_1k": CANONICAL_PROMPTS["code_edit_1k"],
        "sustained_2k": CANONICAL_PROMPTS["sustained_2k"],
        "verbatim_edit_1k": (VERBATIM_PROMPT, 1024),
    }

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.9/lib64:/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    before = nsmi()
    cmd = [str(BIN), "--model", str(MODEL), "--ple-gguf", str(PLE),
           "--dflash", str(DFLASH), "--max-seq", str(args.max_seq), "--kv", "int4", "--serve-stdin"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)

    def run_once(mode, max_new, ids):
        t0 = time.perf_counter()
        proc.stdin.write(f"GEN {mode} {max_new} 248044,248046 {','.join(map(str, ids))}\n")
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
        print(f"READY 128K | VRAM delta={proc_vram_mib} MiB ({proc_vram_mib/1024:.2f} GiB) | RSS={rss_mib} MiB", flush=True)

        # Exact 256-token greedy parity gate for BOTH dflash2 AND hybrid-copy on verbatim_edit_1k!
        v_ids = enc(VERBATIM_PROMPT)
        ns_toks, _ = run_once("nospec", 256, v_ids)
        df_toks, _ = run_once("dflash2", 256, v_ids)
        hc_toks, _ = run_once("hybrid-copy", 256, v_ids)
        assert ns_toks == df_toks, "PARITY FAIL: dflash2 vs nospec on verbatim_edit_1k"
        assert ns_toks == hc_toks, "PARITY FAIL: hybrid-copy vs nospec on verbatim_edit_1k"
        sha = hashlib.sha256(",".join(map(str, ns_toks)).encode()).hexdigest()[:16]
        print(f"PARITY PASS: dflash2 == hybrid-copy == nospec ({len(ns_toks)}/{len(ns_toks)}, {sha})", flush=True)

        modes_out = {}
        for mode in ["dflash2", "hybrid-copy"]:
            modes_out[mode] = {}
            for pname, (ptxt, max_new) in prompts.items():
                pids = enc(ptxt)
                rows = []
                for _ in range(args.trials):
                    _, r = run_once(mode, max_new, pids)
                    rows.append(r)
                w = {
                    "prompt_tokens": len(pids),
                    "max_new": max_new,
                    "output_tokens_median": round(statistics.median([r["output_tokens"] for r in rows]), 1),
                    "occupied_tokens_median": round(statistics.median([r["occupied_tokens"] for r in rows]), 1),
                    "n_trials": args.trials,
                    "dec_tps": summarize([r["dec_tps"] for r in rows]),
                    "wall_tps": summarize([r["wall_tps"] for r in rows]),
                    "pf_tps": summarize([r["pf_tps"] for r in rows]),
                    "ttft_ms": summarize([r["ttft_ms"] for r in rows]),
                    "avg_acc": summarize([r["avg_acc"] for r in rows]),
                    "ms_per_cycle": summarize([r["ms_per_cycle"] for r in rows]),
                    "power_w": summarize([r["power_w"] for r in rows]),
                }
                modes_out[mode][pname] = w
                print(
                    f"[{mode:11s}] {pname:16s}: dec={w['dec_tps']['median']:6.2f} (IQR {w['dec_tps']['iqr']:.2f}) | "
                    f"wall={w['wall_tps']['median']:6.2f} | acc={w['avg_acc']['median']:5.2f} | "
                    f"cyc={w['ms_per_cycle']['median']:5.2f}ms | out={int(w['output_tokens_median'])}",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    receipt = {
        "schema": "qwen4.adaptive_spec.v1",
        "wave": "51",
        "date": time.strftime("%Y-%m-%d"),
        "engine": {
            "binary": str(BIN.relative_to(ROOT)),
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
        "parity_256_verbatim": {
            "prompt": "verbatim_edit_1k",
            "tokens": len(ns_toks),
            "dflash2_exact_match": True,
            "hybrid_copy_exact_match": True,
            "sha256": sha,
        },
        "modes": modes_out,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"SAVED {args.out}", flush=True)

if __name__ == "__main__":
    main()
