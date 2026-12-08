#!/usr/bin/env python3
"""Head-to-head Basalt v0.7.1 benchmark on RTX 5070 Ti using uv CUDA 13 runtime shim."""
import glob, json, os, subprocess, time, urllib.request

ROOT = "/home/kosal/qwen4-35b-a3b-rtx5070ti"
BASALT = f"{ROOT}/engines/basalt-bin/basalt-v0.7.1-linux-x64/bin/basalt"
PACK = f"{ROOT}/models/Basalt/Qwen4-35B-A3B-NVFP4.basalt"
CU13_LIBS = ":".join(glob.glob("/tmp/cu13/lib/python*/site-packages/nvidia/*/lib"))
PORT = 18110
NSMI = "/usr/lib/wsl/lib/nvidia-smi"

PROMPTS = {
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
}

def gpu_stats():
    return subprocess.check_output(
        [NSMI, "--query-gpu=memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()

def main():
    if not os.path.exists(PACK):
        raise SystemExit(f"Missing pack: {PACK}")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{CU13_LIBS}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [BASALT, "serve", PACK, "--python", "/home/kosal/mopd/.venv/bin/python", "--port", str(PORT), "--kv", "q4_0"]
    proc = subprocess.Popen(cmd, env=env, stdout=open("/tmp/basalt_bench.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError("Basalt exited early; check /tmp/basalt_bench.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        out = {}
        for k, p in [("warmup", "Write a hello world in Rust."), *PROMPTS.items()]:
            max_t = 64 if k == "warmup" else 1024
            payload = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": max_t, "temperature": 0.0}
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.loads(r.read().decode())
            dt = time.perf_counter() - t0
            n = d.get("usage", {}).get("completion_tokens", 0)
            if k != "warmup":
                out[k] = {"n": n, "wall": round(n / dt, 2) if dt > 0 else 0, "gpu": gpu_stats()}
                print(k, out[k], flush=True)
        with open(f"{ROOT}/benchmarks/wave16_basalt_v071.json", "w") as f:
            json.dump(out, f, indent=2)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()

if __name__ == "__main__":
    main()
