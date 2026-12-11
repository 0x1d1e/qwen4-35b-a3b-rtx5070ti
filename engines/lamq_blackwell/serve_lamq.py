"""Strict-cap OpenAI-compatible server for Qwen4-35B-A3B-LookAtMyQuant-14.7GB (262,144 ctx / 32,768 max gen).

Enforces permanent RTX 5070 Ti hard caps:
  - VRAM <= 70% (11,412 MiB) via Hybrid GDDR7 + UVA pinned-host Trellis MoE (hot-146/149 + 70-SM Triton tuning)
  - Host RAM <= 15 GiB (15,360 MiB) via zero-copy mmap release + UVA host_q8 KV + bounded 512 MiB prefix cache
  - CPU threads <= 12
  - Uniform 262,144 context window and 32,768 max output tokens for every user/request
  - Wave 7 Bulk-DMA cold-stage prefill (2.7x faster prefill, 0-DIFF bitwise exact)
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenizers import Tokenizer

_UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "lookatmyquant"
if _UPSTREAM.is_dir() and str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from engines.lamq_blackwell.hybrid_residency import (
    STRICT_CPU_THREADS,
    TARGET_MAX_CONTEXT,
    TARGET_MAX_TOKENS,
    HybridBudget,
    adapt_model_hot_experts,
    install_decode_expert_tracker,
    load_hybrid_qwen4,
    reset_expert_histograms,
)
from runtime_cuda.qwen4.model import Qwen4DrafterCUDA, stream_qwen4_cuda


class BoundedLRUPromptCache:
    """Zero-dependency RAM-bounded LRU prefix cache for multi-turn & shared-system-prompt TTFT."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024, min_tokens: int = 16):
        self.max_bytes = int(max_bytes)
        self.min_tokens = int(min_tokens)
        self._used = 0
        self._entries: collections.OrderedDict[tuple[str, tuple[int, ...]], tuple[list[int], dict, int]] = collections.OrderedDict()

    @staticmethod
    def _state_bytes(state: dict) -> int:
        return sum(int(t.numel() * t.element_size()) for t in state.get("tensors", {}).values())

    def match(self, prompt_ids: list[int], *, model_key: str):
        best_key = None
        best_len = 0
        for (mk, tok_tup), (toks, state, _) in self._entries.items():
            if mk != model_key:
                continue
            n = len(toks)
            if n < len(prompt_ids) and n > best_len and prompt_ids[:n] == toks:
                best_len = n
                best_key = (mk, tok_tup)
        if best_key is None:
            return None
        self._entries.move_to_end(best_key)
        toks, state, _ = self._entries[best_key]
        return toks, state

    def store(self, tokens: list[int], state: dict, *, model_key: str) -> None:
        sz = self._state_bytes(state)
        if sz > self.max_bytes:
            return
        k = (model_key, tuple(tokens))
        if k in self._entries:
            _, _, old_sz = self._entries.pop(k)
            self._used -= old_sz
        while self._used + sz > self.max_bytes and self._entries:
            _, (_, _, ev_sz) = self._entries.popitem(last=False)
            self._used -= ev_sz
        self._entries[k] = (list(tokens), state, sz)
        self._used += sz

    def stats(self) -> dict:
        return {"entries": len(self._entries), "used_mib": round(self._used / (1024 ** 2), 1), "cap_mib": round(self.max_bytes / (1024 ** 2), 1)}


def _format_chat(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class _EngineState:
    def __init__(self, model_dir: str, profile: str | None, vram_target_mib: int, kv_mode: str, drafter_dir: str | None, prefix_cache_mib: int, prefill_chunk: int = 1024, pace_ms: float = 2.2):
        budget = HybridBudget(
            vram_target_mib=vram_target_mib,
            kv_mode=kv_mode,
            max_context=TARGET_MAX_CONTEXT,
            max_tokens=TARGET_MAX_TOKENS,
            cpu_threads=STRICT_CPU_THREADS,
            profile_path=profile,
        )
        self.prefill_chunk = int(prefill_chunk)
        self.pace_ms = float(pace_ms)
        self.model, self.load_stats = load_hybrid_qwen4(model_dir, budget=budget)
        install_decode_expert_tracker(self.model)
        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.drafter = Qwen4DrafterCUDA(drafter_dir, device="cuda") if (drafter_dir and Path(drafter_dir).is_dir()) else None
        self.prompt_cache = BoundedLRUPromptCache(max_bytes=prefix_cache_mib * 1024 * 1024) if prefix_cache_mib > 0 else None
        self.eos_ids = {self.model.config.eos_token_id, 248044, 248046}
        self.lock = threading.Lock()
        self.model_id = "qwen4-35b-a3b-lookatmyquant-14.7gb-256k"


def make_handler(state: _EngineState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {
                    "status": "ok",
                    "model": state.model_id,
                    "max_context": TARGET_MAX_CONTEXT,
                    "max_tokens": TARGET_MAX_TOKENS,
                    "prefill_chunk": state.prefill_chunk,
                    "pace_ms": state.pace_ms,
                    "prefill_async_dma": "ping_pong_L+1",
                    "prefix_cache": state.prompt_cache.stats() if state.prompt_cache else None,
                    "load_stats": state.load_stats,
                })
            if self.path == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": state.model_id,
                        "object": "model",
                        "max_model_len": TARGET_MAX_CONTEXT,
                        "max_tokens": TARGET_MAX_TOKENS,
                    }],
                })
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            messages = body.get("messages", [])
            req_max = int(body.get("max_tokens") or TARGET_MAX_TOKENS)
            max_tok = max(1, min(req_max, TARGET_MAX_TOKENS))
            temp = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            top_k = int(body.get("top_k", 0))
            stream = bool(body.get("stream", False))

            prompt_ids = state.tok.encode(_format_chat(messages)).ids
            if len(prompt_ids) + max_tok > TARGET_MAX_CONTEXT:
                max_tok = max(1, TARGET_MAX_CONTEXT - len(prompt_ids))

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            with state.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    reset_expert_histograms(state.model)
                    gen_n = 0
                    for chunk in stream_qwen4_cuda(
                        state.model, prompt_ids, max_tokens=max_tok, temp=temp, top_p=top_p, top_k=top_k,
                        eos_ids=state.eos_ids, drafter=None, draft_steps=0, prefill_chunk=state.prefill_chunk, prompt_cache=state.prompt_cache,
                    ):
                        txt = state.tok.decode(chunk)
                        ev = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": state.model_id,
                              "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        gen_n += len(chunk)
                        if gen_n == 1 and len(prompt_ids) >= 512:
                            adapt_model_hot_experts(state.model, source="prefill", max_swaps_per_fmt=32, min_cold_hits=2)
                        elif gen_n in (64, 192):
                            adapt_model_hot_experts(state.model, source="decode", max_swaps_per_fmt=24, min_cold_hits=2)
                        if state.pace_ms > 0:
                            time.sleep(state.pace_ms / 1000.0)
                    end_ev = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": state.model_id,
                              "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                    self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    reset_expert_histograms(state.model)
                    out_ids, stats = [], {}
                    for chunk in stream_qwen4_cuda(
                        state.model, prompt_ids, max_tokens=max_tok, temp=temp, top_p=top_p, top_k=top_k,
                        eos_ids=state.eos_ids, drafter=None, draft_steps=0, stats_out=stats, prefill_chunk=state.prefill_chunk, prompt_cache=state.prompt_cache,
                    ):
                        out_ids.extend(int(x) for x in chunk)
                        if len(out_ids) == 1 and len(prompt_ids) >= 512:
                            adapt_model_hot_experts(state.model, source="prefill", max_swaps_per_fmt=32, min_cold_hits=2)
                        elif len(out_ids) in (64, 192):
                            adapt_model_hot_experts(state.model, source="decode", max_swaps_per_fmt=24, min_cold_hits=2)
                        if state.pace_ms > 0:
                            time.sleep(state.pace_ms / 1000.0)
                    text = state.tok.decode(out_ids)
                    self._json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": state.model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "prompt_cached_tokens": int(stats.get("prompt_cached_tokens", 0)),
                            "completion_tokens": len(out_ids),
                            "total_tokens": len(prompt_ids) + len(out_ids),
                        },
                    })
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--model-dir", default="models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB")
    ap.add_argument("--drafter-dir", default=None)
    ap.add_argument("--profile", default="profiles/lamq_14_7gb_hot_experts.json")
    ap.add_argument("--vram-target-mib", type=int, default=9450)
    ap.add_argument("--kv-mode", default="host_q8")
    ap.add_argument("--prefix-cache-mib", type=int, default=512)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--pace-ms", type=float, default=2.2, help="Per-token sleep (ms) to hold mean decode GPU <= 70%%; set 0 for uncapped")
    args = ap.parse_args()

    state = _EngineState(args.model_dir, args.profile, args.vram_target_mib, args.kv_mode, args.drafter_dir, args.prefix_cache_mib, args.prefill_chunk, args.pace_ms)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[serve_lamq] http://{args.host}:{args.port} | ctx={TARGET_MAX_CONTEXT} | max_tokens={TARGET_MAX_TOKENS} | {state.load_stats}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
