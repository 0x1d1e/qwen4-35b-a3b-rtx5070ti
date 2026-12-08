#!/usr/bin/env bash
# Setup & pack patched qwen4_fast_iq (with IQ1_S 0-diff parity fix) for RTX 5070 Ti (sm_120).
set -euo pipefail
. "$(dirname "$0")/common.sh"

export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

Q4F_DIR="$QWEN4_ROOT/engines/qwen4_fast"
Q4F_MODELS="$MODELS/qwen4_fast"
PY_BIN="${QWEN4_PY:-/opt/miniforge/envs/ocr/bin/python3.12}"
[ -x "$PY_BIN" ] || PY_BIN="python3"

mkdir -p "$Q4F_MODELS"

if [ ! -d "$Q4F_DIR" ]; then
  git clone --depth 1 https://github.com/chenwainuo/qwen4_fast.git "$Q4F_DIR"
fi

if ! grep -q "struct block_iq1_s" "$Q4F_DIR/csrc/ggml_iq_common.cuh"; then
  echo "[qwen4_fast] Applying patches/qwen4_fast_iq1s.patch..."
  (cd "$Q4F_DIR" && git apply "$QWEN4_ROOT/patches/qwen4_fast_iq1s.patch")
fi

if [ ! -x "$Q4F_DIR/qwen4_fast_iq" ]; then
  echo "[qwen4_fast] Compiling qwen4_fast_iq for sm_120..."
  nvcc -O3 -std=c++17 --use_fast_math --extra-device-vectorization -gencode "arch=compute_120a,code=sm_120a" \
    "$Q4F_DIR/csrc/engine_iq.cu" -lcublas -o "$Q4F_DIR/qwen4_fast_iq"
fi

if [ ! -f "$Q4F_MODELS/dflash2_q4.q4iq" ] || [ ! -d "$Q4F_MODELS/tokenizer-compat" ]; then
  echo "[qwen4_fast] Downloading dflash2_q4.q4iq + tokenizer-compat (~425 MiB)..."
  PYTHONNOUSERSITE=1 "$PY_BIN" - "$Q4F_MODELS" <<'PY'
import os, shutil, sys
from huggingface_hub import snapshot_download
out = sys.argv[1]
snapshot_download(
    repo_id="chenwainuo/Qwen4-35B-A3B-qwen4_fast",
    allow_patterns=["iq3_xxs/dflash2_q4.q4iq", "tokenizer-compat/*"],
    local_dir=out,
)
src = os.path.join(out, "iq3_xxs", "dflash2_q4.q4iq")
dst = os.path.join(out, "dflash2_q4.q4iq")
if os.path.exists(src) and not os.path.exists(dst):
    shutil.move(src, dst)
PY
fi

if [ ! -f "$Q4F_MODELS/sub10g.q4iq" ]; then
  echo "[qwen4_fast] Packing GSQ-RCO-Sub10G-MTP (+ BF16 embed_tokens -> 0-VRAM UVA RAM)..."
  PYTHONNOUSERSITE=1 "$PY_BIN" - "$Q4F_DIR" "$MODELS" "$Q4F_MODELS/sub10g.q4iq" <<'PY'
import sys
sys.path.insert(0, f"{sys.argv[1]}/tools")
import pack_gguf_iq as P

models, out_path = sys.argv[2], sys.argv[3]
sub_path = f"{models}/GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf"
iq2_path = f"{models}/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"

r_iq2 = P.GGUFReaderFast(iq2_path)
orig_init = P.GGUFReaderFast.__init__
def patched_init(self, path):
    orig_init(self, path)
    if path == sub_path:
        self._iq2 = r_iq2
        self.tensors["token_embd.weight"] = r_iq2.tensors["token_embd.weight"]
orig_get = P.GGUFReaderFast.get_bytes
orig_view = P.GGUFReaderFast.get_view
P.GGUFReaderFast.__init__ = patched_init
P.GGUFReaderFast.get_bytes = lambda self, n: orig_get(self._iq2, n) if (n == "token_embd.weight" and hasattr(self, "_iq2")) else orig_get(self, n)
P.GGUFReaderFast.get_view  = lambda self, n: orig_view(self._iq2, n) if (n == "token_embd.weight" and hasattr(self, "_iq2")) else orig_view(self, n)

P.pack_target_gguf(sub_path, out_path)
PY
fi

if [ ! -f "$Q4F_MODELS/dflash2_q8.q4iq" ]; then
  echo "[qwen4_fast] Packing DFlash2 Q8_0..."
  PYTHONNOUSERSITE=1 "$PY_BIN" - "$Q4F_DIR" "$MODELS" "$Q4F_MODELS" <<'PY'
import struct, sys
sys.path.insert(0, f"{sys.argv[1]}/tools")
import pack_gguf_iq as P

models, q4f_models = sys.argv[2], sys.argv[3]
q4_path = f"{q4f_models}/dflash2_q4.q4iq"
q8_gguf = f"{models}/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
out_path = f"{q4f_models}/dflash2_q8.q4iq"

f4 = open(q4_path, "rb")
magic, ver, n_tens, data_start, total_size = struct.unpack("<QIIQQ", f4.read(32))
assert magic == P.Q4IQ_MAGIC
q4_entries = []
for _ in range(n_tens):
    name = f4.read(128).split(b"\x00", 1)[0].decode("ascii")
    abs_off, nb, gtype, ndim, d0, d1, d2, d3 = struct.unpack("<QQII4q", f4.read(56))
    q4_entries.append((name, abs_off, nb, gtype, [d0, d1, d2, d3][:ndim]))

rg = P.GGUFReaderFast(q8_gguf)
w = P.Q4IQWriter(out_path)
for name, abs_off, nb, gtype, dims in q4_entries:
    if gtype == P.GGML_Q4_0:
        if name == "fc": raw = rg.get_bytes("fc.weight")
        elif name.endswith(".qkv"): l = name[1]; raw = rg.get_bytes(f"blk.{l}.attn_q.weight") + rg.get_bytes(f"blk.{l}.attn_k.weight") + rg.get_bytes(f"blk.{l}.attn_v.weight")
        elif name.endswith(".o"): l = name[1]; raw = rg.get_bytes(f"blk.{l}.attn_output.weight")
        elif name.endswith(".gu"): l = name[1]; raw = rg.get_bytes(f"blk.{l}.ffn_gate.weight") + rg.get_bytes(f"blk.{l}.ffn_up.weight")
        elif name.endswith(".dn"): l = name[1]; raw = rg.get_bytes(f"blk.{l}.ffn_down.weight")
        else: raise ValueError(name)
        w.add_raw(name, raw, P.GGML_Q8_0, dims)
    else:
        f4.seek(abs_off)
        w.add_raw(name, f4.read(nb), gtype, dims)
w.finalize()
f4.close()
PY
fi

echo "[qwen4_fast] Ready! Launch with: ./scripts/launch.sh qwen4fast"
