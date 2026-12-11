#!/usr/bin/env python3
"""Thin zero-PyTorch OpenAI-compatible server wrapping native blackwell_lamq --daemon."""
import argparse, json, subprocess, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenizers import Tokenizer


class NativeDaemonClient:
    def __init__(self, binary: str, model_dir: str, max_seq: int, vram_target_mib: float, pace_ms: float):
        self.tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        self.eos_ids = {248046, 248044, 151645, 151643}
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [
                binary,
                "--model-dir", model_dir,
                "--max-seq", str(max_seq),
                "--vram-target-mib", str(vram_target_mib),
                "--pace-ms", str(pace_ms),
                "--daemon",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def generate(self, messages, max_tokens: int = 512):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        prompt_ids = self.tok.encode("".join(parts), add_special_tokens=False).ids
        req = json.dumps({"prompt_ids": prompt_ids, "max_tokens": max_tokens})
        with self.lock:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        res = json.loads(line)
        toks = []
        for t in res.get("tokens", []):
            if t in self.eos_ids:
                break
            toks.append(t)
        return self.tok.decode(toks, skip_special_tokens=True), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./engines/blackwell_lamq/blackwell_lamq")
    ap.add_argument("--model-dir", default="models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--vram-target-mib", type=float, default=11150.0)
    ap.add_argument("--pace-ms", type=float, default=0.0)
    args = ap.parse_args()

    client = NativeDaemonClient(args.binary, args.model_dir, args.max_seq, args.vram_target_mib, args.pace_ms)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": "blackwell-lamq-qwen4-35b-a3b", "object": "model"}]})
            else:
                self._json(200, {"status": "ok"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode() or "{}")
            text, meta = client.generate(req.get("messages", []), int(req.get("max_tokens", 512)))
            self._json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", "blackwell-lamq-qwen4-35b-a3b"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": meta["prompt_len"], "completion_tokens": meta["gen_len"], "total_tokens": meta["prompt_len"] + meta["gen_len"]},
                "timings": {"decode_tps": meta["decode_tps"], "prefill_tps": meta["prefill_tps"]},
            })

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
