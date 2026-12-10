#!/usr/bin/env python3
"""Wave 107: Collect 120K+ token on-policy coding/edit/tool-call + code-prefill TRC2 traces
(ids + d_df_taps[10240] + exact pre-lm_head final_h[2048]) for soft-KL DFlash2 distillation.
Strictly disjoint from scripts/bench_protocol_v2.py benchmark prompts."""
import os
import sys
import time
import subprocess
from pathlib import Path
from tokenizers import Tokenizer

ROOT = os.environ.get("QWEN4_ROOT", str(Path(__file__).resolve().parent.parent))
TOK_PATH = f"{ROOT}/models/DFlash2/tokenizer-compat/tokenizer.json"

# (max_new, prompt) — 50 diverse prompts strictly disjoint from bench_protocol_v2.py
ON_POLICY_PROMPTS: list[tuple[int, str]] = [
    # 20 systems & algorithms prompts
    (512, "Write a Rust lock-free MPSC ring buffer with cache-line padding and unit tests."),
    (512, "Implement a Python asyncio rate-limited HTTP fetcher with exponential backoff and jitter."),
    (512, "Write a C++17 B+ tree in-memory index supporting range scans and point deletes."),
    (512, "Implement a Rust CLI argument parser using std::env::args without external crates."),
    (512, "Write a CUDA kernel in C++ for warp-level parallel prefix sum (exclusive scan) over FP32 arrays."),
    (512, "Implement a Python LRU cache with TTL expiration and thread safety using RLock."),
    (512, "Write a Rust parser for a subset of JSON supporting objects, arrays, strings, numbers, and booleans."),
    (512, "Implement a Go HTTP reverse proxy with circuit breaker and health checks."),
    (512, "Write a TypeScript typed event emitter with once, off, and async iterator support."),
    (512, "Implement a C++17 arena allocator with alignment support and RAII scope reset."),
    (512, "Write a Python SQLite migration runner with checksums and transactional rollback."),
    (512, "Implement a Rust binary min-heap priority queue with decrease-key support."),
    (512, "Write a Bash script that monitors disk usage, rotates logs with gzip, and emits JSON metrics."),
    (512, "Implement a Python tokenizer BPE merge trainer on a list of strings."),
    (512, "Write a C++17 thread pool with work-stealing deques and std::future return values."),
    (512, "Implement a Rust TCP echo server with graceful shutdown on SIGINT using std::net."),
    (512, "Write a Rust CRC32C implementation with a 256-entry lookup table and tests."),
    (512, "Implement a Go bounded worker pool with context cancellation and error aggregation."),
    (512, "Write a Python dataclasses-based config loader with env var overrides and schema validation."),
    (512, "Implement a C++17 intrusive doubly-linked list with O(1) splice and erase."),

    # 15 code-editing / refactoring / bug-fix / verbatim-copy prompts
    (512, "Refactor this Python function to eliminate O(N^2) string concatenation and add type hints, preserving exact behavior:\ndef build_csv(rows):\n    s = ''\n    for r in rows:\n        line = ''\n        for x in r:\n            line += str(x) + ','\n        s += line[:-1] + '\\n'\n    return s\n"),
    (512, "Fix the race condition and memory leak in this C++17 cache class and return the full corrected code:\nclass Cache {\n    std::unordered_map<std::string, std::string*> m;\npublic:\n    void put(std::string k, std::string v) { m[k] = new std::string(v); }\n    std::string get(std::string k) { return m.count(k) ? *m[k] : \"\"; }\n};\n"),
    (512, "Add retry with exponential backoff and timeout handling to this Rust function, keeping the signature and existing error types verbatim:\npub fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {\n    let mut buf = Vec::new();\n    let mut stream = std::net::TcpStream::connect(url).map_err(|e| e.to_string())?;\n    std::io::Read::read_to_end(&mut stream, &mut buf).map_err(|e| e.to_string())?;\n    Ok(buf)\n}\n"),
    (512, "Edit this Python parser to also handle escaped quotes inside strings while keeping all untouched lines verbatim:\ndef split_tokens(line: str) -> list[str]:\n    out, cur, in_q = [], [], False\n    for ch in line:\n        if ch == '\"':\n            in_q = not in_q\n        elif ch == ' ' and not in_q:\n            if cur: out.append(''.join(cur)); cur = []\n        else:\n            cur.append(ch)\n    if cur: out.append(''.join(cur))\n    return out\n"),
    (512, "Optimize this CUDA kernel to use shared memory tiling and avoid bank conflicts, returning the complete updated kernel:\n__global__ void transpose(const float* in, float* out, int W, int H) {\n    int x = blockIdx.x * blockDim.x + threadIdx.x;\n    int y = blockIdx.y * blockDim.y + threadIdx.y;\n    if (x < W && y < H) out[x * H + y] = in[y * W + x];\n}\n"),
    (512, "Convert this synchronous Python file processor into an async generator using asyncio.to_thread, preserving all function names and docstrings:\ndef process_logs(paths: list[str]) -> list[dict]:\n    \"\"\"Parse JSONL log files and count errors per service.\"\"\"\n    counts = {}\n    for p in paths:\n        with open(p) as f:\n            for line in f:\n                rec = json.loads(line)\n                if rec.get('level') == 'ERROR':\n                    svc = rec.get('service', 'unknown')\n                    counts[svc] = counts.get(svc, 0) + 1\n    return [{'service': k, 'errors': v} for k, v in sorted(counts.items())]\n"),
    (512, "Fix the integer overflow and off-by-one bug in this C++ binary search and add boundary unit tests:\nint lower_bound_idx(const std::vector<int>& a, int target) {\n    int lo = 0, hi = a.size() - 1;\n    while (lo < hi) {\n        int mid = (lo + hi) / 2;\n        if (a[mid] < target) lo = mid + 1;\n        else hi = mid;\n    }\n    return lo;\n}\n"),
    (512, "Update this Go HTTP handler to enforce a 1MB request body limit, validate Content-Type application/json, and return structured JSON errors, keeping the rest identical:\nfunc handleIngest(w http.ResponseWriter, r *http.Request) {\n    var payload map[string]any\n    if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {\n        http.Error(w, err.Error(), 400)\n        return\n    }\n    w.WriteHeader(200)\n    w.Write([]byte(\"ok\"))\n}\n"),
    (512, "Rewrite this TypeScript class to use strict readonly fields and immutable builder methods while keeping all method names:\nexport class QueryBuilder {\n  table: string;\n  wheres: string[] = [];\n  limitVal: number | null = null;\n  constructor(table: string) { this.table = table; }\n  where(cond: string) { this.wheres.push(cond); return this; }\n  limit(n: number) { this.limitVal = n; return this; }\n  build(): string {\n    let sql = `SELECT * FROM ${this.table}`;\n    if (this.wheres.length) sql += ` WHERE ${this.wheres.join(' AND ')}`;\n    if (this.limitVal !== null) sql += ` LIMIT ${this.limitVal}`;\n    return sql;\n  }\n}\n"),
    (512, "Copy this exact Rust struct and impl block verbatim, changing ONLY the ring capacity from fixed 64 to a const generic N:\n#[derive(Debug)]\npub struct Ring64<T> {\n    buf: [Option<T>; 64],\n    head: usize,\n    tail: usize,\n    len: usize,\n}\nimpl<T> Ring64<T> {\n    pub fn new() -> Self {\n        Self { buf: std::array::from_fn(|_| None), head: 0, tail: 0, len: 0 }\n    }\n    pub fn push(&mut self, v: T) -> Result<(), T> {\n        if self.len == 64 { return Err(v); }\n        self.buf[self.tail] = Some(v);\n        self.tail = (self.tail + 1) % 64;\n        self.len += 1;\n        Ok(())\n    }\n    pub fn pop(&mut self) -> Option<T> {\n        if self.len == 0 { return None; }\n        let v = self.buf[self.head].take();\n        self.head = (self.head + 1) % 64;\n        self.len -= 1;\n        v\n    }\n}\n"),
    (512, "Copy this exact Python config dict verbatim, changing ONLY `timeout_sec` from 30 to 120 and `max_retries` from 3 to 5:\nCONFIG = {\n    'service': 'telemetry-ingestor',\n    'version': '2.4.1',\n    'listen_host': '0.0.0.0',\n    'listen_port': 8443,\n    'timeout_sec': 30,\n    'max_retries': 3,\n    'batch_size': 256,\n    'compression': 'zstd',\n    'tls': {'enabled': True, 'min_version': '1.3', 'cert_path': '/etc/certs/server.pem'},\n    'metrics': {'enabled': True, 'path': '/metrics', 'interval_ms': 5000},\n}\n"),
    (512, "Add structured logging and context-manager cleanup to this Python DB wrapper while preserving all existing method signatures:\nclass Store:\n    def __init__(self, path: str):\n        self.conn = sqlite3.connect(path)\n    def get(self, k: str):\n        row = self.conn.execute('SELECT v FROM kv WHERE k=?', (k,)).fetchone()\n        return row[0] if row else None\n    def put(self, k: str, v: str):\n        self.conn.execute('INSERT OR REPLACE INTO kv(k,v) VALUES(?,?)', (k, v))\n        self.conn.commit()\n"),
    (512, "Patch this Bash deploy script to enable `set -euo pipefail`, quote all variable expansions, and verify sha256sum before extracting:\n#!/bin/bash\nART=$1\nDEST=$2\ncurl -sL $ART -o /tmp/pkg.tar.gz\ntar -xzf /tmp/pkg.tar.gz -C $DEST\nrm /tmp/pkg.tar.gz\necho deployed to $DEST\n"),
    (512, "Fix the SQL injection vulnerability and add cursor pagination to this Python endpoint:\ndef list_orders(conn, customer_id: str, limit: int = 50):\n    q = f\"SELECT id, total, created_at FROM orders WHERE customer_id = '{customer_id}' ORDER BY id DESC LIMIT {limit}\"\n    return conn.execute(q).fetchall()\n"),
    (512, "Add AVX2 SIMD vectorization with a scalar tail fallback to this C++ dot product function, keeping the exact signature:\nfloat dot_f32(const float* a, const float* b, size_t n) {\n    float acc = 0.0f;\n    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];\n    return acc;\n}\n"),

    # 10 multi-step JSON tool-calling prompts
    (384, "You have tools: search_code(pattern, path), edit_file(path, old, new), run_tests(target). Output ONLY a JSON array of 3 tool calls to find a memory leak in src/cache.rs, patch it, and run cargo test."),
    (384, "You have tools: query_db(sql), export_csv(rows, file), notify(channel, msg). Output ONLY a JSON array of 3 tool calls to audit failed logins in the last 24h, export them to /tmp/audit.csv, and alert #sec-ops."),
    (384, "You have tools: list_pods(namespace), get_logs(pod, tail), restart_deploy(name, namespace). Output ONLY a JSON array of 3 tool calls to inspect crashing pods in prod, fetch last 200 log lines of api-7d9f, and restart api."),
    (384, "You have tools: git_diff(base), lint_files(paths), open_pr(title, body, branch). Output ONLY a JSON array of 3 tool calls to diff against main, lint src/router.py, and open a PR on branch fix/router-timeout."),
    (384, "You have tools: fetch_metrics(service, window), scale_replicas(service, count), create_incident(title, severity). Output ONLY a JSON array of 3 tool calls to check p99 latency for checkout over 15m, scale to 8 replicas, and open a SEV2 incident."),
    (384, "You have tools: read_yaml(path), validate_schema(data, schema), apply_manifest(path). Output ONLY a JSON array of 3 tool calls to read k8s/ingress.yaml, validate against schemas/ingress.json, and apply it."),
    (384, "You have tools: scan_deps(manifest), bump_pkg(name, version), run_ci(workflow). Output ONLY a JSON array of 3 tool calls to scan Cargo.toml, bump openssl to 0.10.68, and trigger ci-security."),
    (384, "You have tools: inspect_table(db, table), create_index(db, table, cols), explain_query(db, sql). Output ONLY a JSON array of 3 tool calls to inspect events in analytics.db, index (tenant_id, ts), and explain a range query."),
    (384, "You have tools: profile_cpu(pid, seconds), symbolicate(trace_path), upload_report(path, bucket). Output ONLY a JSON array of 3 tool calls to profile PID 4120 for 30s, symbolicate /tmp/cpu.perf, and upload to s3://perf-traces."),
    (384, "You have tools: parse_pcap(file, filter), block_ip(cidr, ttl_sec), write_ticket(queue, summary). Output ONLY a JSON array of 3 tool calls to filter SYN floods in /var/log/net.pcap, block 203.0.113.0/24 for 3600s, and file a netsec ticket."),

    # 5 long-form 1024-token prompts (matching SUSTAINED_16K coding structure)
    (1024, "Design and implement a complete single-file Rust LSM-tree key-value store with WAL, memtable, SSTable flush, bloom filter, and compaction, including unit tests."),
    (1024, "Design and implement a complete single-file C++17 HTTP/1.1 epoll server with keep-alive, chunked transfer decoding, static file serving, and graceful shutdown."),
    (1024, "Design and implement a complete Python async distributed task queue with Redis-like RESP protocol parser, visibility timeouts, dead-letter queue, and unit tests."),
    (1024, "Design and implement a complete CUDA + C++17 batched GEMV library for Q4_0 and Q8_0 quantized matrices with warp reductions, verification harness, and error bounds."),
    (1024, "Design and implement a complete TypeScript reactive state graph (signals, computed, effects, batching, cycle detection) with a full test suite."),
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
    out_bin = sys.argv[1] if len(sys.argv) > 1 else "/tmp/df_coding_traces_v2.bin"
    tok = Tokenizer.from_file(TOK_PATH)
    t0 = time.monotonic()

    print(f"[collect] Generating {len(ON_POLICY_PROMPTS)} on-policy coding/edit/tool-call traces...", flush=True)
    proc = start_engine(dump_path=None)
    seqs = []
    for idx, (max_new, p) in enumerate(ON_POLICY_PROMPTS):
        p_ids = tok.encode(format_chat(p)).ids
        gen_ids = send_gen(proc, "dflash2", max_new, p_ids)
        full = p_ids + gen_ids
        seqs.append(full)
        print(f"  [{idx+1:2d}/{len(ON_POLICY_PROMPTS)}] prompt={len(p_ids)} gen={len(gen_ids)} total={len(full)}", flush=True)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait()
    n_onp = len(seqs)
    onp_toks = sum(len(s) for s in seqs)

    # Add ~80K tokens of real multi-language code from repo (strictly excluding bench_protocol_v2.py!)
    code_candidates = [
        "engines/blackwell_q4km/csrc/cpu_cold_moe.hpp",
        "engines/blackwell_q4km/csrc/engine_contracts.hpp",
        "engines/blackwell_q4km/csrc/model_format_iq.hpp",
        "engines/blackwell_q4km/csrc/engine_iq.cu",
        "engines/blackwell_q4km/csrc/kernels_iq_sm86.cuh",
        "engines/blackwell_q4km/tools/serve_q4km.py",
        "scripts/train_dflash2_coding.py",
        "tests/test_cold_moe.cpp",
        "tests/test_contracts.cpp",
        "tests/test_release_gate.py",
        "tests/test_serve_worker.py",
        "tests/test_dflash2_q4.py",
    ]
    code_toks_added = 0
    for cf in code_candidates:
        if code_toks_added >= 85000:
            break
        fp = Path(ROOT) / cf
        if fp.exists():
            ids = tok.encode(fp.read_text(errors="ignore")).ids
            for off in range(0, len(ids), 1024):
                if code_toks_added >= 85000:
                    break
                chunk = ids[off : off + 1024]
                if len(chunk) >= 256:
                    seqs.append(chunk)
                    code_toks_added += len(chunk)

    tot_toks = sum(len(s) for s in seqs)
    print(f"[collect] Dumping {len(seqs)} TRC2 seqs (onp={n_onp}/{onp_toks} tok + code={len(seqs)-n_onp}/{code_toks_added} tok = {tot_toks} tok) to {out_bin}...", flush=True)

    proc = start_engine(dump_path=out_bin)
    for idx, s in enumerate(seqs):
        send_gen(proc, "nospec", 1, s)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(seqs):
            print(f"  [dump {idx+1:3d}/{len(seqs)}] elapsed={time.monotonic()-t0:.1f}s", flush=True)
    proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait()

    sz_mb = os.path.getsize(out_bin) / (1024 * 1024)
    print(f"[collect] DONE: {len(seqs)} seqs ({n_onp} on-policy), {tot_toks} tokens, {sz_mb:.1f} MiB in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
