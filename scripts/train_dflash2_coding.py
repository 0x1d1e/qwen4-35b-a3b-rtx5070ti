#!/usr/bin/env python3
"""Wave 107: Large-Scale On-Policy + Top-K Soft-KL DFlash2 Coding Distillation.

Single canonical implementation of:
  1. Q4IQCodec: binary reader/writer for Q4IQ v1 files + vectorized Q4_0 / Q8_0 codecs.
  2. q4_0_ste: exact bit-matched GPU Straight-Through Estimator for GGML Q4_0.
  3. DFlash2Model: exact 5-layer PyTorch implementation matching engines/blackwell_q4km.
  4. TRC1/TRC2 trace loader + teacher-argmax parity gate + Top-K Soft-KL distillation.
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Q4IQ_MAGIC = 0x31514934514E434E  # "NCNQ4IQ1"
Q4IQ_VERSION = 1
TRACE_MAGIC_V1 = 0x54524331  # "TRC1" (ids + taps)
TRACE_MAGIC_V2 = 0x54524332  # "TRC2" (ids + taps + final_h)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

DF_NUM_LAYERS = 5
DF_BLOCK_SIZE = 8
DF_SLIDING_WIN = 2048
DF_MASK_TOKEN_ID = 248077
HIDDEN_SIZE = 2048
RMS_NORM_EPS = 1e-6
ROPE_THETA = 10000000.0

Q4_TENSOR_NAMES = {"fc"} | {
    f"D{l}.{s}" for l in range(DF_NUM_LAYERS) for s in ("qkv", "o", "gu", "dn")
}
UNTOUCHED_TENSOR_NAMES = {"sel.hproj", "sel.pred_cb", "sel.succ_cb"}


# ============================================================================
# Canonical Q4_0 / Q8_0 / Q4IQ Binary Codec + Exact STE Fake-Quant
# ============================================================================
def dequantize_q4_0_bytes(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    numel = math.prod(shape)
    assert numel % 32 == 0, f"Q4_0 numel {numel} not divisible by 32"
    n_blk = numel // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0
    w = np.concatenate([lo, hi], axis=1) * d
    return torch.from_numpy(w.reshape(shape))


def quantize_q4_0_bytes(w: torch.Tensor) -> bytes:
    wf = w.detach().to(torch.float32).cpu().contiguous().numpy().reshape(-1, 32)
    idx = np.argmax(np.abs(wf), axis=1)
    max_signed = wf[np.arange(wf.shape[0]), idx]
    d_fp16 = (max_signed / -8.0).astype(np.float16)
    d_eff = d_fp16.astype(np.float32)[:, None]
    inv_d = np.where(d_eff != 0.0, 1.0 / d_eff, 0.0)
    q = np.clip(np.floor(wf * inv_d + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((wf.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_fp16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def q4_0_ste(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        wf = w.float().reshape(-1, 32)
        idx = wf.abs().argmax(dim=1, keepdim=True)
        max_signed = wf.gather(1, idx)
        d = (max_signed / -8.0).to(torch.float16).to(torch.float32)
        inv_d = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.clamp(torch.floor(wf * inv_d + 8.5), 0.0, 15.0)
        wq = ((q - 8.0) * d).reshape_as(w).to(w.dtype)
    return w + (wq - w).detach()


def dequantize_q8_0_bytes(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    numel = math.prod(shape)
    assert numel % 32 == 0, f"Q8_0 numel {numel} not divisible by 32"
    n_blk = numel // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    w = (qs * d).reshape(shape)
    return torch.from_numpy(w).to(torch.bfloat16)


class Q4IQCodec:
    HEADER_FMT = "<QIIQQ"
    HEADER_SIZE = struct.calcsize(HEADER_FMT)
    ENTRY_FMT = "<128sQQII4q"
    ENTRY_SIZE = struct.calcsize(ENTRY_FMT)

    def __init__(self, path: str):
        self.path = path
        self.entries: list[dict] = []
        self.by_name: dict[str, dict] = {}
        with open(path, "rb") as f:
            hdr = f.read(self.HEADER_SIZE)
            magic, ver, n_tensors, data_offset, total_size = struct.unpack(self.HEADER_FMT, hdr)
            assert magic == Q4IQ_MAGIC, f"Bad magic {hex(magic)}"
            assert ver == Q4IQ_VERSION, f"Bad version {ver}"
            self.data_offset = data_offset
            self.total_size = total_size
            for _ in range(n_tensors):
                eb = f.read(self.ENTRY_SIZE)
                name_b, off, nb, gt, ndim, s0, s1, s2, s3 = struct.unpack(self.ENTRY_FMT, eb)
                name = name_b.split(b"\x00", 1)[0].decode("utf-8")
                shape = tuple(x for x in (s0, s1, s2, s3)[:ndim])
                ent = {
                    "name": name,
                    "offset": off,
                    "nbytes": nb,
                    "ggml_type": gt,
                    "ndim": ndim,
                    "shape": shape,
                    "raw_shape": (s0, s1, s2, s3),
                }
                self.entries.append(ent)
                self.by_name[name] = ent

    def read_raw(self, name: str) -> bytes:
        ent = self.by_name[name]
        with open(self.path, "rb") as f:
            f.seek(ent["offset"])
            return f.read(ent["nbytes"])

    def read_tensor(self, name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        ent = self.by_name[name]
        raw = self.read_raw(name)
        gt = ent["ggml_type"]
        shape = ent["shape"]
        if gt == GGML_TYPE_BF16:
            return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape).clone().to(dtype)
        if gt == GGML_TYPE_F32:
            return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape).clone().to(dtype)
        if gt == GGML_TYPE_Q4_0:
            return dequantize_q4_0_bytes(raw, shape).to(dtype)
        if gt == GGML_TYPE_Q8_0:
            return dequantize_q8_0_bytes(raw, shape).to(dtype)
        raise ValueError(f"Unsupported ggml_type {gt} for {name}")

    def write_updated(self, out_path: str, updated_tensors: dict[str, torch.Tensor]) -> None:
        tmp_path = out_path + ".tmp"
        with open(self.path, "rb") as src, open(tmp_path, "wb") as dst:
            src.seek(0)
            dst.write(src.read(self.data_offset))
            for ent in self.entries:
                name, off, nb, gt = ent["name"], ent["offset"], ent["nbytes"], ent["ggml_type"]
                if name in updated_tensors:
                    t = updated_tensors[name]
                    if gt == GGML_TYPE_Q4_0:
                        raw = quantize_q4_0_bytes(t)
                    elif gt == GGML_TYPE_BF16:
                        raw = t.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    else:
                        raise ValueError(f"Cannot encode ggml_type {gt} for {name}")
                    assert len(raw) == nb, f"Byte size mismatch for {name}: {len(raw)} != {nb}"
                else:
                    src.seek(off)
                    raw = src.read(nb)
                cur = dst.tell()
                if cur < off:
                    dst.write(b"\x00" * (off - cur))
                else:
                    dst.seek(off)
                dst.write(raw)
            cur = dst.tell()
            if cur < self.total_size:
                dst.write(b"\x00" * (self.total_size - cur))
        os.replace(tmp_path, out_path)


# ============================================================================
# Exact PyTorch DFlash2 Model (Matches kernels_iq_sm86.cuh + engine_iq.cu)
# ============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    ang = positions.to(torch.float64).unsqueeze(-1) * inv_freq.to(torch.float64)
    c = torch.cos(ang).to(torch.float32)
    s = torch.sin(ang).to(torch.float32)
    xf = x.float()
    x1, x2 = xf[..., :64], xf[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def grouped_conv(x: torch.Tensor, coeffs: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    c0 = coeffs[..., (side * 2 + 0) * 128 : (side * 2 + 1) * 128].repeat_interleave(16, dim=-1)
    c1 = coeffs[..., (side * 2 + 1) * 128 : (side * 2 + 2) * 128].repeat_interleave(16, dim=-1)
    y = (base[side, 0].float() + c0.float()) * x.float()
    x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
    y = y + (base[side, 1].float() + c1.float()) * x_prev.float()
    return y.to(x.dtype)


def topk_soft_kl_loss(
    student_logits: torch.Tensor,  # [M, 7, V]
    teacher_logits: torch.Tensor,  # [M, 7, V]
    topk: int = 32,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact full-vocab student log-softmax evaluated on teacher's top-K support.
    Returns (kl_per_pos [M, 7], teacher_argmax [M, 7]).
    """
    with torch.no_grad():
        t_vals, t_idx = torch.topk(teacher_logits.float(), k=topk, dim=-1)  # [M, 7, K]
        t_probs = F.softmax(t_vals / temp, dim=-1)
        t_logp = F.log_softmax(t_vals / temp, dim=-1)
        t_argmax = t_idx[..., 0]
    s_scaled = student_logits.float() / temp
    s_lse = torch.logsumexp(s_scaled, dim=-1, keepdim=True)  # [M, 7, 1]
    s_logp_k = s_scaled.gather(-1, t_idx) - s_lse  # [M, 7, K]
    kl = (t_probs * (t_logp - s_logp_k)).sum(dim=-1) * (temp * temp)
    return kl, t_argmax


class DFlash2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_norm = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16))
        self.post_norm = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16))
        self.q_norm = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.k_norm = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.qkv = nn.Parameter(torch.empty(2560, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.o = nn.Parameter(torch.empty(HIDDEN_SIZE, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.gu = nn.Parameter(torch.empty(12288, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.dn = nn.Parameter(torch.empty(HIDDEN_SIZE, 6144, dtype=torch.bfloat16))
        self.aconv_base = nn.Parameter(torch.empty(2, 2, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.aconv_proj = nn.Parameter(torch.empty(512, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.mconv_base = nn.Parameter(torch.empty(2, 2, HIDDEN_SIZE, dtype=torch.bfloat16))
        self.mconv_proj = nn.Parameter(torch.empty(512, HIDDEN_SIZE, dtype=torch.bfloat16))


class DFlash2Model(nn.Module):
    def __init__(self, use_qat: bool = False):
        super().__init__()
        self.use_qat = use_qat
        self.fc = nn.Parameter(torch.empty(HIDDEN_SIZE, 10240, dtype=torch.bfloat16))
        self.hidden_norm = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16))
        self.layers = nn.ModuleList([DFlash2Layer() for _ in range(DF_NUM_LAYERS)])
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, dtype=torch.float64) * 2.0 / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _q4(self, w: torch.Tensor) -> torch.Tensor:
        return q4_0_ste(w) if self.use_qat else w

    @classmethod
    def from_q4iq(cls, path: str, device: str = "cpu", use_qat: bool = False) -> tuple["DFlash2Model", Q4IQCodec]:
        codec = Q4IQCodec(path)
        m = cls(use_qat=use_qat)
        with torch.no_grad():
            m.fc.copy_(codec.read_tensor("fc", torch.bfloat16))
            m.hidden_norm.copy_(codec.read_tensor("hidden_norm", torch.bfloat16))
            m.norm.copy_(codec.read_tensor("norm", torch.bfloat16))
            for l in range(DF_NUM_LAYERS):
                dl = m.layers[l]
                p = f"D{l}."
                dl.in_norm.copy_(codec.read_tensor(p + "in_norm", torch.bfloat16))
                dl.post_norm.copy_(codec.read_tensor(p + "post_norm", torch.bfloat16))
                dl.q_norm.copy_(codec.read_tensor(p + "q_norm", torch.bfloat16))
                dl.k_norm.copy_(codec.read_tensor(p + "k_norm", torch.bfloat16))
                dl.qkv.copy_(codec.read_tensor(p + "qkv", torch.bfloat16))
                dl.o.copy_(codec.read_tensor(p + "o", torch.bfloat16))
                dl.gu.copy_(codec.read_tensor(p + "gu", torch.bfloat16))
                dl.dn.copy_(codec.read_tensor(p + "dn", torch.bfloat16))
                dl.aconv_base.copy_(codec.read_tensor(p + "aconv.base", torch.bfloat16))
                dl.aconv_proj.copy_(codec.read_tensor(p + "aconv.proj", torch.bfloat16))
                dl.mconv_base.copy_(codec.read_tensor(p + "mconv.base", torch.bfloat16))
                dl.mconv_proj.copy_(codec.read_tensor(p + "mconv.proj", torch.bfloat16))
        return m.to(device), codec

    def export_state_for_q4iq(self) -> dict[str, torch.Tensor]:
        out = {"fc": self.fc, "hidden_norm": self.hidden_norm, "norm": self.norm}
        for l in range(DF_NUM_LAYERS):
            dl = self.layers[l]
            p = f"D{l}."
            out[p + "in_norm"] = dl.in_norm
            out[p + "post_norm"] = dl.post_norm
            out[p + "q_norm"] = dl.q_norm
            out[p + "k_norm"] = dl.k_norm
            out[p + "qkv"] = dl.qkv
            out[p + "o"] = dl.o
            out[p + "gu"] = dl.gu
            out[p + "dn"] = dl.dn
            out[p + "aconv.base"] = dl.aconv_base
            out[p + "aconv.proj"] = dl.aconv_proj
            out[p + "mconv.base"] = dl.mconv_base
            out[p + "mconv.proj"] = dl.mconv_proj
        return out

    def forward_blocks(
        self,
        taps: torch.Tensor,
        ctx_positions: torch.Tensor,
        block_embeds: torch.Tensor,
        anchor_ctx_lens: torch.Tensor,
        anchor_abs_pos: torch.Tensor,
    ) -> torch.Tensor:
        device = taps.device
        S = taps.shape[0]
        M = block_embeds.shape[0]

        ctx_h = rms_norm(F.linear(taps, self._q4(self.fc)), self.hidden_norm)

        b_idx = torch.arange(DF_BLOCK_SIZE, device=device)
        q_pos = anchor_abs_pos[:, None] + b_idx[None, :]
        s_idx = torch.arange(S, device=device)[None, None, :]
        ctx_valid = (s_idx < anchor_ctx_lens[:, None, None]) & (
            ctx_positions[None, None, :] >= (q_pos[:, :, None] - DF_SLIDING_WIN + 1)
        )
        blk_causal = torch.tril(torch.ones((8, 8), dtype=torch.bool, device=device))[None, :, :].expand(M, -1, -1)
        attn_mask = torch.cat([ctx_valid, blk_causal], dim=-1).unsqueeze(1)

        x = block_embeds
        xn = rms_norm(x, self.layers[0].in_norm)

        for l in range(DF_NUM_LAYERS):
            dl = self.layers[l]
            w_qkv = self._q4(dl.qkv)
            ctx_kv = F.linear(ctx_h, w_qkv[2048:2560])
            ctx_k = apply_rope_neox(rms_norm(ctx_kv[:, :256].view(S, 2, 128), dl.k_norm), ctx_positions[:, None], self.inv_freq)
            ctx_v = ctx_kv[:, 256:].view(S, 2, 128)
            ctx_k_h = ctx_k.transpose(0, 1).unsqueeze(0).expand(M, -1, -1, -1).repeat_interleave(8, dim=1)
            ctx_v_h = ctx_v.transpose(0, 1).unsqueeze(0).expand(M, -1, -1, -1).repeat_interleave(8, dim=1)

            a_coeffs = F.linear(xn, dl.aconv_proj)
            c1 = grouped_conv(xn, a_coeffs, dl.aconv_base, side=0)

            qkv = F.linear(c1, w_qkv)
            q = apply_rope_neox(rms_norm(qkv[..., :2048].view(M, 8, 16, 128), dl.q_norm), q_pos[:, :, None], self.inv_freq)
            k = apply_rope_neox(rms_norm(qkv[..., 2048:2304].view(M, 8, 2, 128), dl.k_norm), q_pos[:, :, None], self.inv_freq)
            v = qkv[..., 2304:].view(M, 8, 2, 128)

            q_h = q.transpose(1, 2)
            k_h = k.transpose(1, 2).repeat_interleave(8, dim=1)
            v_h = v.transpose(1, 2).repeat_interleave(8, dim=1)

            attn_out = F.scaled_dot_product_attention(
                q_h, torch.cat([ctx_k_h, k_h], dim=2), torch.cat([ctx_v_h, v_h], dim=2),
                attn_mask=attn_mask, scale=1.0 / math.sqrt(128.0)
            ).transpose(1, 2).contiguous().view(M, 8, HIDDEN_SIZE)
            o_out = F.linear(attn_out, self._q4(dl.o))

            x = x + grouped_conv(o_out, a_coeffs, dl.aconv_base, side=1)
            xn = rms_norm(x, dl.post_norm)

            m_coeffs = F.linear(xn, dl.mconv_proj)
            mc1 = grouped_conv(xn, m_coeffs, dl.mconv_base, side=0)
            gu = F.linear(mc1, self._q4(dl.gu))
            dn = F.linear(F.silu(gu[..., :6144]) * gu[..., 6144:], self._q4(dl.dn))

            x = x + grouped_conv(dn, m_coeffs, dl.mconv_base, side=1)
            next_norm = self.layers[l + 1].in_norm if (l + 1 < DF_NUM_LAYERS) else self.norm
            xn = rms_norm(x, next_norm)

        return xn[:, 1:8, :]


# ============================================================================
# Trace Dataset Loader (TRC1 & TRC2) & Evaluation
# ============================================================================
_MMAP_HANDLES: list = []


def load_traces(path_spec: str) -> list[dict]:
    """Zero-copy mmap TRC1/TRC2 trace loader supporting single files, comma lists, or globs.

    Keeps host RAM near O(1) even for 2M+ token (46+ GiB) distillation datasets.
    """
    import glob as _glob
    import mmap as _mmap

    paths: list[str] = []
    for part in str(path_spec).split(","):
        part = part.strip()
        if not part:
            continue
        matched = sorted(_glob.glob(part))
        paths.extend(matched if matched else [part])

    traces: list[dict] = []
    for path in paths:
        f = open(path, "rb")
        fsize = os.fstat(f.fileno()).st_size
        if fsize == 0:
            f.close()
            continue
        mm = _mmap.mmap(f.fileno(), 0, access=_mmap.ACCESS_READ)
        _MMAP_HANDLES.append((f, mm))
        off = 0
        while off + 8 <= fsize:
            magic, n = struct.unpack_from("<II", mm, off)
            off += 8
            assert magic in (TRACE_MAGIC_V1, TRACE_MAGIC_V2), f"Bad trace magic {hex(magic)} in {path}"
            ids_bytes = n * 4
            taps_bytes = n * 10240 * 2
            fh_bytes = (n * HIDDEN_SIZE * 2) if magic == TRACE_MAGIC_V2 else 0
            if off + ids_bytes + taps_bytes + fh_bytes > fsize:
                break
            ids = np.frombuffer(mm, dtype=np.int32, count=n, offset=off)
            off += ids_bytes
            taps_u16 = np.frombuffer(mm, dtype=np.uint16, count=n * 10240, offset=off).reshape(n, 10240)
            off += taps_bytes
            final_h_u16 = None
            if magic == TRACE_MAGIC_V2:
                final_h_u16 = np.frombuffer(mm, dtype=np.uint16, count=n * HIDDEN_SIZE, offset=off).reshape(n, HIDDEN_SIZE)
                off += fh_bytes
            if n >= 32:
                traces.append({"n": n, "ids": ids, "taps_u16": taps_u16, "final_h_u16": final_h_u16})
    return traces


def build_block_embeds(embed_w: torch.Tensor, anchor_ids: torch.Tensor, mask_embed: torch.Tensor) -> torch.Tensor:
    M = anchor_ids.shape[0]
    return torch.cat([embed_w[anchor_ids].unsqueeze(1), mask_embed.view(1, 1, HIDDEN_SIZE).expand(M, 7, -1)], dim=1)


@torch.no_grad()
def verify_teacher_final_h(tr: dict, lm_head_w: torch.Tensor, device: str) -> float:
    """Verify final_h[t] @ lm_head.T argmax matches on-policy generated ids[t+1]."""
    if tr["final_h_u16"] is None or tr["n"] < 128:
        return -1.0
    # Check generated tail (last 200 tokens where prompt ended and greedy generation ran)
    n = tr["n"]
    s = max(64, n - 200)
    fh = torch.from_numpy(np.array(tr["final_h_u16"][s : n - 1], copy=True)).view(torch.bfloat16).to(device)
    logits = F.linear(fh, lm_head_w)
    preds = logits.argmax(dim=-1).cpu().numpy()
    tgts = tr["ids"][s + 1 : n]
    return float((preds == tgts).mean())


@torch.no_grad()
def evaluate_model(
    model: DFlash2Model,
    val_traces: list[dict],
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    mask_embed: torch.Tensor,
    device: str,
    stride: int = 8,
    max_ctx: int = 1024,
) -> dict:
    model.eval()
    total_blocks = 0
    total_acc = 0.0
    pos_correct = np.zeros(7, dtype=np.int64)
    total_loss = 0.0

    for tr in val_traces:
        n = tr["n"]
        if n < 24:
            continue
        ids = tr["ids"]
        taps_t = torch.from_numpy(np.array(tr["taps_u16"], copy=True)).view(torch.bfloat16)
        anchors = list(range(16, n - 8, stride))
        for i in range(0, len(anchors), 32):
            sub = anchors[i : i + 32]
            t_min = max(0, sub[0] - max_ctx)
            t_max = sub[-1]
            taps_sub = taps_t[t_min:t_max].to(device)
            ctx_pos = torch.arange(t_min, t_max, dtype=torch.int64, device=device)
            ctx_lens = torch.tensor([t - t_min for t in sub], dtype=torch.int64, device=device)
            abs_pos = torch.tensor(sub, dtype=torch.int64, device=device)
            anc_ids = torch.tensor([int(ids[t]) for t in sub], dtype=torch.int64, device=device)
            tgts = torch.from_numpy(np.stack([ids[t + 1 : t + 8] for t in sub])).to(device=device, dtype=torch.int64)

            blk_emb = build_block_embeds(embed_w, anc_ids, mask_embed)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                h = model.forward_blocks(taps_sub, ctx_pos, blk_emb, ctx_lens, abs_pos)
                logits = F.linear(h, lm_head_w)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgts.reshape(-1))
            total_loss += float(loss.item()) * len(sub)

            matches = (logits.argmax(dim=-1) == tgts).cpu().numpy()
            pos_correct += matches.sum(axis=0)
            for row in matches:
                run = 0
                for ok in row:
                    if ok:
                        run += 1
                    else:
                        break
                total_acc += 1.0 + run
            total_blocks += len(sub)

    return {
        "n_blocks": total_blocks,
        "val_loss": round(total_loss / max(1, total_blocks), 4),
        "expected_acc": round(total_acc / max(1, total_blocks), 4),
        "pos_top1": [round(float(c) / max(1, total_blocks), 4) for c in pos_correct],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--base-dflash", default="models/DFlash2/dflash2_q4.q4iq")
    ap.add_argument("--target-model", default="models/Qwen4-35B-A3B-Cyber-Q4_K_M/cyber_q4km.q4iq")
    ap.add_argument("--out-dflash", default="models/DFlash2/dflash2_coding_q4.q4iq")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--blocks-per-step", type=int, default=24)
    ap.add_argument("--ctx-chunk", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--pos-gamma", type=float, default=0.82)
    ap.add_argument("--kl-alpha", type=float, default=0.7, help="Weight on Top-K Soft-KL vs hard CE when TRC2 final_h is present")
    ap.add_argument("--kl-topk", type=int, default=32)
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--on-policy-count", type=int, default=50, help="First K traces are on-policy generations (2.5x sampling weight)")
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--bf16-only", action="store_true", help="Freeze all Q4_0 weights; train only BF16 aconv/mconv/norms")
    ap.add_argument("--on-policy-only", action="store_true")
    ap.add_argument("--anchor-wd", type=float, default=0.05, help="L2 proximal regularization toward stock weights")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    traces = load_traces(args.traces)
    has_trc2 = all(t["final_h_u16"] is not None for t in traces)
    rng = np.random.default_rng(args.seed)
    onp_idx = list(range(min(args.on_policy_count, len(traces))))
    off_idx = [] if args.on_policy_only else list(range(len(onp_idx), len(traces)))
    val_onp = set(rng.choice(onp_idx, size=min(8, max(2, len(onp_idx) // 6)), replace=False).tolist())
    val_off = set(rng.choice(off_idx, size=min(8, max(2, len(off_idx) // 10)), replace=False).tolist()) if off_idx else set()
    val_idx = val_onp | val_off

    pool_idx = onp_idx if args.on_policy_only else list(range(len(traces)))
    train_traces = [(i < len(onp_idx), traces[i]) for i in pool_idx if i not in val_idx]
    val_onp_traces = [traces[i] for i in sorted(val_onp)]
    val_all_traces = [traces[i] for i in sorted(val_idx)]
    print(
        f"[train] {len(traces)} traces ({sum(t['n'] for t in traces)} tok) | TRC2={has_trc2} | "
        f"train={len(train_traces)} | val_onp={len(val_onp_traces)} val_all={len(val_all_traces)} | "
        f"QAT={not args.no_qat and not args.bf16_only} bf16_only={args.bf16_only}",
        flush=True,
    )

    tgt_codec = Q4IQCodec(args.target_model)
    embed_w = tgt_codec.read_tensor("embed_tokens", torch.bfloat16).to(device)
    lm_head_w = tgt_codec.read_tensor("lm_head", torch.bfloat16).to(device)
    mask_embed = embed_w[DF_MASK_TOKEN_ID].clone()

    if has_trc2 and val_onp_traces:
        tm = verify_teacher_final_h(val_onp_traces[0], lm_head_w, device)
        print(f"[gate] TEACHER final_h argmax match on on-policy tail: {tm*100:.2f}%", flush=True)
        if tm < 0.90:
            raise RuntimeError(f"TEACHER final_h PARITY GATE FAILED: {tm*100:.2f}% < 90%!")

    model, df_codec = DFlash2Model.from_q4iq(args.base_dflash, device=device, use_qat=(not args.no_qat and not args.bf16_only))

    base_onp = evaluate_model(model, val_onp_traces, embed_w, lm_head_w, mask_embed, device)
    base_all = evaluate_model(model, val_all_traces, embed_w, lm_head_w, mask_embed, device)
    print(f"[gate] BASELINE STOCK on-policy: {json.dumps(base_onp)}", flush=True)
    print(f"[gate] BASELINE STOCK all-val  : {json.dumps(base_all)}", flush=True)
    if base_onp["expected_acc"] < 1.8:
        raise RuntimeError(f"PARITY GATE FAILED: stock on-policy E[acc]={base_onp['expected_acc']}")

    if args.bf16_only:
        model.use_qat = False
        q4_param_names = {"fc"} | {f"layers.{l}.{s}" for l in range(DF_NUM_LAYERS) for s in ("qkv", "o", "gu", "dn")}
        for n_p, p in model.named_parameters():
            if n_p in q4_param_names:
                p.requires_grad_(False)
            else:
                p.data = p.data.float()
    else:
        for p in model.parameters():
            p.data = p.data.float()

    trainable_params = [(n_p, p) for n_p, p in model.named_parameters() if p.requires_grad]
    stock_anchor = {n_p: p.detach().clone() for n_p, p in trainable_params}
    print(f"[train] Trainable params: {sum(p.numel() for _, p in trainable_params)/1e6:.2f}M (anchor_wd={args.anchor_wd}, kl_alpha={args.kl_alpha})", flush=True)

    pos_weights = torch.tensor([args.pos_gamma ** k for k in range(7)], dtype=torch.float32, device=device)
    pos_weights = pos_weights / pos_weights.mean()

    optimizer = torch.optim.AdamW([p for _, p in trainable_params], lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    warmup_steps = max(40, args.steps // 12)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    tr_weights = np.array([(2.5 if is_onp else 1.0) * max(1, t["n"] - 24) for is_onp, t in train_traces], dtype=np.float64)
    tr_weights /= tr_weights.sum()

    best_score = base_onp["expected_acc"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        model.train()
        is_onp, tr = train_traces[int(rng.choice(len(train_traces), p=tr_weights))]
        n, ids, taps_u16, fh_u16 = tr["n"], tr["ids"], tr["taps_u16"], tr["final_h_u16"]
        if n - 8 > args.ctx_chunk:
            win_start = int(rng.integers(0, n - 8 - args.ctx_chunk))
            win_end = win_start + args.ctx_chunk
        else:
            win_start, win_end = 0, n - 8
        lo_t, hi_t = win_start + 8, win_end
        if hi_t <= lo_t:
            continue
        anchors = rng.integers(lo_t, hi_t, size=args.blocks_per_step)
        t_max = int(anchors.max())

        taps_sub = torch.from_numpy(np.array(taps_u16[win_start:t_max], copy=True)).view(torch.bfloat16).to(device)
        ctx_pos = torch.arange(win_start, t_max, dtype=torch.int64, device=device)
        ctx_lens = torch.tensor([int(t) - win_start for t in anchors], dtype=torch.int64, device=device)
        abs_pos = torch.tensor([int(t) for t in anchors], dtype=torch.int64, device=device)
        anc_ids = torch.tensor([int(ids[t]) for t in anchors], dtype=torch.int64, device=device)
        tgts = torch.from_numpy(np.stack([ids[t + 1 : t + 8] for t in anchors])).to(device=device, dtype=torch.int64)

        blk_emb = build_block_embeds(embed_w, anc_ids, mask_embed)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_blocks(taps_sub, ctx_pos, blk_emb, ctx_lens, abs_pos)
            logits = F.linear(h, lm_head_w)  # [M, 7, V]
            if fh_u16 is not None and args.kl_alpha > 0.0:
                fh_blk = torch.from_numpy(np.stack([fh_u16[t : t + 7] for t in anchors])).view(torch.bfloat16).to(device)
                with torch.no_grad():
                    t_logits = F.linear(fh_blk, lm_head_w)  # [M, 7, V]
                kl_tok, t_argmax = topk_soft_kl_loss(logits, t_logits, topk=args.kl_topk, temp=args.kl_temp)
                # On-policy traces supervise hard CE on actual generated ids; code-prefill traces supervise on teacher argmax!
                ce_tgts = tgts if is_onp else t_argmax
                ce_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ce_tgts.reshape(-1), reduction="none").view(-1, 7)
                loss = args.kl_alpha * (kl_tok * pos_weights[None, :]).mean() + (1.0 - args.kl_alpha) * (ce_tok * pos_weights[None, :]).mean()
            else:
                ce_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgts.reshape(-1), reduction="none").view(-1, 7)
                loss = (ce_tok * pos_weights[None, :]).mean()

            if args.anchor_wd > 0.0:
                reg = sum((p - stock_anchor[n_p]).pow(2).mean() for n_p, p in trainable_params) / len(trainable_params)
                loss = loss + args.anchor_wd * reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable_params], 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += float(loss.item())

        if step % args.eval_every == 0 or step == args.steps:
            avg_l = running_loss / args.eval_every
            running_loss = 0.0
            vm_onp = evaluate_model(model, val_onp_traces, embed_w, lm_head_w, mask_embed, device)
            vm_all = evaluate_model(model, val_all_traces, embed_w, lm_head_w, mask_embed, device)
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[step {step:4d}/{args.steps}] loss={avg_l:.4f} | "
                f"onp_acc={vm_onp['expected_acc']:.3f} (base {base_onp['expected_acc']:.3f}) | "
                f"all_acc={vm_all['expected_acc']:.3f} (base {base_all['expected_acc']:.3f}) "
                f"val_l={vm_onp['val_loss']:.3f} lr={lr_now:.2e} t={time.time()-t0:.1f}s",
                flush=True,
            )
            if vm_onp["expected_acc"] > best_score:
                best_score = vm_onp["expected_acc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"[export] Best on-policy E[acc]={best_score:.3f} (vs stock {base_onp['expected_acc']:.3f}). Writing {args.out_dflash}...", flush=True)
    exp_state = model.export_state_for_q4iq()
    if args.bf16_only:
        exp_state = {k: v for k, v in exp_state.items() if k not in Q4_TENSOR_NAMES}
    df_codec.write_updated(args.out_dflash, exp_state)

    q_model, _ = DFlash2Model.from_q4iq(args.out_dflash, device=device, use_qat=False)
    q_onp = evaluate_model(q_model, val_onp_traces, embed_w, lm_head_w, mask_embed, device)
    q_all = evaluate_model(q_model, val_all_traces, embed_w, lm_head_w, mask_embed, device)
    print(f"[gate] POST-Q4_0 RELOADED on-policy: {json.dumps(q_onp)}", flush=True)
    print(f"[gate] POST-Q4_0 RELOADED all-val  : {json.dumps(q_all)}", flush=True)
    print(
        f"[done] onp E[acc]: {base_onp['expected_acc']:.3f} -> {q_onp['expected_acc']:.3f} "
        f"({q_onp['expected_acc'] - base_onp['expected_acc']:+.3f}) | "
        f"all E[acc]: {base_all['expected_acc']:.3f} -> {q_all['expected_acc']:.3f} "
        f"({q_all['expected_acc'] - base_all['expected_acc']:+.3f}) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
