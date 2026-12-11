#!/usr/bin/env python3
"""Resumable HumanEval+ (evalplus/humanevalplus, 164 tasks) evaluator for zako OpenAI servers.

Usage:
  python3 scripts/eval_humaneval_plus.py --url http://127.0.0.1:8080 --out benchmarks/humaneval_plus_lamq.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from huggingface_hub import hf_hub_download

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_tasks():
    path = hf_hub_download("evalplus/humanevalplus", "test.jsonl", repo_type="dataset")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.S)
    code = blocks[-1] if blocks else text
    code = code.strip("\n")
    # If the model returned the complete function definition, prepend imports from prompt
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.M):
        import_lines = [
            ln for ln in prompt.splitlines()
            if ln.startswith("import ") or ln.startswith("from ")
        ]
        prefix = "\n".join(import_lines) + "\n\n" if import_lines else ""
        return prefix + code + "\n"
    # Otherwise treat as function body completion appended to prompt
    if not code.startswith((" ", "\t")):
        code = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
    return prompt + "\n" + code + "\n"


def grade_task(solution_code: str, test_code: str, entry_point: str, timeout: float = 10.0):
    program = f"{solution_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(program)
        tf_path = tf.name
    try:
        p = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p.returncode == 0:
            return True, "ok"
        err = (p.stderr or p.stdout or "").strip().splitlines()
        return False, (err[-1][:200] if err else f"rc={p.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exec_err:{e}"
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def query_model(base_url: str, model: str, prompt: str, max_tokens: int, thinking: bool,
                temperature: float | None, timeout: float = 600.0):
    user_msg = (
        "Complete the following Python function. Return ONLY the complete Python function "
        "inside a single ```python``` code block, with no extra explanation.\n\n"
        f"```python\n{prompt}```"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": max_tokens,
        "enable_thinking": thinking,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "reasoning_effort": "high" if thinking else "off",
        },
    }
    if temperature is not None:
        payload["temperature"] = temperature
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=timeout) as r:
        j = json.loads(r.read().decode("utf-8"))
    wall = round(time.monotonic() - t0, 2)
    msg = (j.get("choices") or [{}])[0].get("message") or {}
    t = j.get("timings") or {}
    u = j.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "tg_tps": round(t.get("predicted_per_second") or t.get("decode_tps") or 0.0, 2),
        "out_tokens": u.get("completion_tokens") or 0,
        "wall_s": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="zako-qwen4-35b-a3b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true", help="Enable thinking mode (default: non-thinking for fast code gen)")
    ap.add_argument("--temperature", type=float, default=None, help="Override temperature (default: server Qwen4 preset)")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = all 164)")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    tasks = load_tasks()
    if args.limit > 0:
        tasks = tasks[: args.limit]

    done = {}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["task_id"]] = rec

    passed = sum(1 for r in done.values() if r.get("passed"))
    total = len(done)
    print(f"[HumanEval+] Loaded {len(tasks)} tasks ({total} already done, {passed} passed)", flush=True)

    with open(args.out, "a", encoding="utf-8") as fout:
        for i, task in enumerate(tasks, 1):
            tid = task["task_id"]
            if tid in done:
                continue
            res = query_model(args.url, args.model, task["prompt"], args.max_tokens, args.thinking, args.temperature, args.timeout)
            code = extract_code(res["content"], task["prompt"], task["entry_point"])
            ok, reason = grade_task(code, task["test"], task["entry_point"])
            total += 1
            if ok:
                passed += 1
            rec = {
                "task_id": tid,
                "entry_point": task["entry_point"],
                "passed": ok,
                "reason": reason,
                "tg_tps": res["tg_tps"],
                "out_tokens": res["out_tokens"],
                "wall_s": res["wall_s"],
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if i % 10 == 0 or not ok or i == len(tasks):
                pct = 100.0 * passed / total
                print(f"[{total:3d}/{len(tasks)}] {tid:<14s} {'PASS' if ok else 'FAIL':4s} ({reason[:40]}) | {res['tg_tps']:5.1f} tok/s | pass@1={passed}/{total} ({pct:.2f}%)", flush=True)

    pct = round(100.0 * passed / max(1, total), 2)
    summary = {
        "benchmark": "HumanEval+",
        "total": total,
        "passed": passed,
        "pass_at_1_pct": pct,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    sum_path = args.out.replace(".jsonl", ".summary.json")
    with open(sum_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, indent=2)
    print(f"\n[HumanEval+ DONE] {passed}/{total} ({pct:.2f}%) -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
