#!/usr/bin/env python3
"""Wave 112: Resumable, sharded 2M+ token TRC2 collector for DFlash2 Soft-KL distillation.

Combines:
  - Shard 0 (optional): On-policy generations from Qwen4-35B-A3B-Cyber-Q4_K_M (strictly disjoint from bench_protocol_v2.py)
  - Shards 1..N: Diverse multi-language coding Q&A from ise-uiuc/Magicoder-OSS-Instruct-75K
    formatted in exact Qwen4 chat template, dumped via prefill TRC2 (~1,000-1,200 tok/s -> ~3-4 min per 200K shard).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer

ROOT = os.environ.get("QWEN4_ROOT", str(Path(__file__).resolve().parent.parent))
TOK_PATH = f"{ROOT}/models/DFlash2/tokenizer-compat/tokenizer.json"


def format_chat_qa(problem: str, solution: str | None = None) -> str:
    s = f"<|im_start|>user\n{problem.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    if solution is not None:
        s += f"{solution.strip()}<|im_end|>\n"
    return s


def start_engine(dump_path: str | None = None) -> subprocess.Popen:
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
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env
    )
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine exited before READY")
        if line.strip() == "READY":
            return proc


def send_gen(proc: subprocess.Popen, mode: str, max_new: int, ids: list[int]) -> list[int]:
    proc.stdin.write(f"GEN {mode} {max_new} - {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    out_ids: list[int] = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine EOF")
        s = line.strip()
        if s.startswith("T "):
            out_ids.extend(int(x) for x in s.split()[1].split(",") if x)
        elif s.startswith("DONE "):
            return out_ids


def iter_magicoder_seqs(tok: Tokenizer, max_seq_len: int = 1536, min_seq_len: int = 128):
    from huggingface_hub import hf_hub_download
    jsonl_path = hf_hub_download(
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "data-oss_instruct-decontaminated.jsonl",
        repo_type="dataset",
    )
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prob = row.get("problem") or ""
            sol = row.get("solution") or ""
            if not prob or not sol:
                continue
            ids = tok.encode(format_chat_qa(prob, sol), add_special_tokens=False).ids
            if len(ids) < min_seq_len:
                continue
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
            yield ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=f"{ROOT}/logs/trc2_2m")
    ap.add_argument("--target-tokens", type=int, default=2_000_000)
    ap.add_argument("--shard-tokens", type=int, default=200_000)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--skip-onpolicy", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(TOK_PATH)
    t0 = time.monotonic()

    n_shards = max(1, (args.target_tokens + args.shard_tokens - 1) // args.shard_tokens)
    seq_iter = iter_magicoder_seqs(tok, max_seq_len=args.max_seq_len)

    # Pre-load shard 0 on-policy prompts from collect_df_coding_traces if requested
    onp_prompts = []
    if not args.skip_onpolicy:
        sys.path.insert(0, f"{ROOT}/scripts")
        try:
            import collect_df_coding_traces as c_old
            onp_prompts = list(c_old.ON_POLICY_PROMPTS)
        except Exception:
            onp_prompts = []

    tot_dumped = 0
    for shard_idx in range(n_shards):
        shard_path = out_dir / f"shard_{shard_idx:03d}.trc2"
        done_flag = out_dir / f"shard_{shard_idx:03d}.done.json"
        if done_flag.exists() and shard_path.exists():
            meta = json.loads(done_flag.read_text())
            tot_dumped += meta.get("tokens", 0)
            # Advance iterator proportionally so resumed shards don't duplicate
            to_skip = meta.get("magicoder_seqs", meta.get("seqs", 0) if (shard_idx > 0 or args.skip_onpolicy) else 0)
            for _ in range(to_skip):
                next(seq_iter, None)
            print(f"[shard {shard_idx:03d}] SKIP (already done: {meta.get('tokens', 0)} tok)", flush=True)
            continue

        target_this = min(args.shard_tokens, args.target_tokens - tot_dumped)
        if target_this <= 0:
            break

        seqs: list[list[int]] = []
        toks_this = 0

        if shard_idx == 0 and not args.skip_onpolicy and onp_prompts:
            print(f"[shard 000] Generating {len(onp_prompts)} on-policy sequences...", flush=True)
            proc_g = start_engine(dump_path=None)
            try:
                for i, (max_new, p) in enumerate(onp_prompts):
                    if toks_this >= target_this:
                        break
                    p_ids = tok.encode(format_chat_qa(p, None), add_special_tokens=False).ids
                    g_ids = send_gen(proc_g, "dflash2", min(max_new, 512), p_ids)
                    full = (p_ids + g_ids)[:args.max_seq_len]
                    if len(full) >= 64:
                        seqs.append(full)
                        toks_this += len(full)
                    if (i + 1) % 10 == 0:
                        print(f"  [onp {i+1}/{len(onp_prompts)}] toks={toks_this}", flush=True)
            finally:
                proc_g.stdin.write("QUIT\n"); proc_g.stdin.flush(); proc_g.wait()

        # Fill remainder of shard from Magicoder-OSS-Instruct-75K
        magicoder_seqs = 0
        while toks_this < target_this:
            s = next(seq_iter, None)
            if s is None:
                break
            seqs.append(s)
            toks_this += len(s)
            magicoder_seqs += 1

        tmp_path = str(shard_path) + ".tmp"
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        print(f"[shard {shard_idx:03d}] Dumping {len(seqs)} seqs ({toks_this} tok) -> {shard_path.name}...", flush=True)
        ts = time.monotonic()
        proc = start_engine(dump_path=tmp_path)
        dumped_so_far = 0
        try:
            for idx, s in enumerate(seqs):
                send_gen(proc, "nospec", 1, s)
                dumped_so_far += len(s)
                if (idx + 1) % 50 == 0 or (idx + 1) == len(seqs):
                    dt = time.monotonic() - ts
                    print(f"  [shard {shard_idx:03d} {idx+1}/{len(seqs)}] {dumped_so_far}/{toks_this} tok ({dumped_so_far / max(dt, 1e-3):.0f} tok/s, elapsed={dt:.1f}s)", flush=True)
        finally:
            proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait()

        os.replace(tmp_path, shard_path)
        sz_mb = shard_path.stat().st_size / (1024 * 1024)
        done_flag.write_text(json.dumps({"shard": shard_idx, "seqs": len(seqs), "magicoder_seqs": magicoder_seqs, "tokens": toks_this, "size_mb": round(sz_mb, 1)}))
        tot_dumped += toks_this
        print(f"[shard {shard_idx:03d}] DONE: {toks_this} tok ({sz_mb:.1f} MiB) | total={tot_dumped}/{args.target_tokens} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    print(f"[collect_2m] ALL DONE: {tot_dumped} tokens in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
