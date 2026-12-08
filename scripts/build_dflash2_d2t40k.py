#!/usr/bin/env python3
"""Pack Basalt's 40,282 frequency-ranked Qwen4 draft vocab (d2t + sliced output.weight) into DFlash2 GGUF."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../engines/llama.cpp/gguf-py"))
import gguf

VOCAB_TXT = sys.argv[1] if len(sys.argv) > 1 else "data/draft-vocab/qwen4-mtp.txt"
DF2_IN = sys.argv[2] if len(sys.argv) > 2 else "models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf"
DF2_OUT = sys.argv[3] if len(sys.argv) > 3 else "models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0-d2t40k.gguf"
TARGET_SHARDS = [
    "/home/kosal/mopd/runs/qwen4-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "/home/kosal/mopd/runs/qwen4-gguf/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "/home/kosal/mopd/runs/qwen4-gguf/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]

base_ids = []
prev = -1
with open(VOCAB_TXT) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for tok in line.split():
            tid = int(tok)
            if tid < prev:
                prev = -2
                break
            base_ids.append(tid)
            prev = tid
        if prev == -2:
            break
d2t = np.array(base_ids, dtype=np.int64)
print(f"Loaded base draft vocab: {len(d2t)} ids (min={d2t.min()}, max={d2t.max()})", flush=True)

out_tensor = None
for sp in TARGET_SHARDS:
    r = gguf.GGUFReader(sp)
    for t in r.tensors:
        if t.name == "output.weight":
            out_tensor = t
            print(f"Found output.weight in {os.path.basename(sp)}: shape={t.shape}, type={t.tensor_type}, nbytes={t.n_bytes}", flush=True)
            break
    if out_tensor is not None:
        break
assert out_tensor is not None

n_cols, n_rows = int(out_tensor.shape[0]), int(out_tensor.shape[1])
row_bytes = out_tensor.n_bytes // n_rows
raw_2d = out_tensor.data.view(np.uint8).reshape(n_rows, row_bytes)
sliced_raw = np.ascontiguousarray(raw_2d[d2t])
print(f"Sliced output.weight: {n_rows} -> {len(d2t)} rows ({sliced_raw.nbytes / (1024**2):.2f} MiB vs {out_tensor.n_bytes / (1024**2):.2f} MiB)", flush=True)

rd = gguf.GGUFReader(DF2_IN)
arch = rd.fields["general.architecture"].contents()
wr = gguf.GGUFWriter(DF2_OUT, arch)
for k, field in rd.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    vtype = field.types[0]
    val = field.contents()
    if vtype == gguf.GGUFValueType.ARRAY: wr.add_array(k, val)
    elif vtype == gguf.GGUFValueType.STRING: wr.add_string(k, val)
    elif vtype == gguf.GGUFValueType.UINT32: wr.add_uint32(k, int(val))
    elif vtype == gguf.GGUFValueType.INT32: wr.add_int32(k, int(val))
    elif vtype == gguf.GGUFValueType.FLOAT32: wr.add_float32(k, float(val))
    elif vtype == gguf.GGUFValueType.BOOL: wr.add_bool(k, bool(val))
    elif vtype == gguf.GGUFValueType.UINT64: wr.add_uint64(k, int(val))
    elif vtype == gguf.GGUFValueType.INT64: wr.add_int64(k, int(val))
    elif vtype == gguf.GGUFValueType.UINT16: wr.add_uint16(k, int(val))
    elif vtype == gguf.GGUFValueType.UINT8: wr.add_uint8(k, int(val))

for t in rd.tensors:
    wr.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

wr.add_tensor("d2t", d2t, raw_dtype=gguf.GGMLQuantizationType.I64)
wr.add_tensor("output.weight", sliced_raw, raw_dtype=out_tensor.tensor_type)

wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
print(f"WROTE {DF2_OUT} ({os.path.getsize(DF2_OUT)/(1024**2):.2f} MiB)", flush=True)
