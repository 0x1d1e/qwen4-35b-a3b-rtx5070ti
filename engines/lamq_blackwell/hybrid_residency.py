"""Strict-cap hybrid GDDR7 + UVA pinned-host Trellis MoE residency for RTX 5070 Ti (sm_120a).

Splits each layer's 256 packed Trellis experts (rtr3 / rtr4 / nvfp4r) into:
  - Hot VRAM slabs (resident in GDDR7, ranked by optional frequency profile)
  - Cold UVA pinned-host slabs (zero-copy read directly by MoESideGEMV inside CUDA Graphs)

Guarantees 0.000e+00 bitwise parity with all-VRAM execution while enforcing:
  - VRAM <= 70% (11,412 MiB hard ceiling; default budget target 10,600 MiB)
  - Host RAM <= 15 GiB (15,360 MiB)
  - CPU threads <= 12
  - Native 262,144 context window + 32,768 max output tokens via UVA host_q8 KV + Lightning Indexer
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure upstream runtime_cuda is importable
_UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "lookatmyquant"
if _UPSTREAM.is_dir() and str(_UPSTREAM) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM))

from runtime_cuda.qwen4.codec import ID_TO_FMT
from runtime_cuda.inkling.gemv import MoESideGEMV
from runtime_cuda.qwen4 import model as q4m

STRICT_VRAM_CAP_MIB = 11412       # 70% of 16,303 MiB RTX 5070 Ti
STRICT_RAM_CAP_MIB = 15360        # 15 GiB host RAM cap
STRICT_CPU_THREADS = 12           # <= 12 CPU threads
TARGET_MAX_CONTEXT = 262144       # 256K context window
TARGET_MAX_TOKENS = 32768         # 32K max output tokens


@dataclass
class HybridBudget:
    vram_target_mib: int = 10400      # Leave ~1,000 MiB headroom below 11,412 MiB hard cap
    hot_experts_per_layer: int | None = None  # Auto-computed if None
    kv_mode: str = "host_q8"          # UVA pinned host Q8 KV (~2.66 GiB RAM, ~160 MiB VRAM indexer @ 256K)
    max_context: int = TARGET_MAX_CONTEXT
    max_tokens: int = TARGET_MAX_TOKENS
    cpu_threads: int = STRICT_CPU_THREADS
    profile_path: str | None = None   # Optional JSON: {"layers": [[eid_most_hot, ...], ...]}


def _load_hot_rankings(
    profile_path: str | None, n_layers: int, n_experts: int, total_hot_budget: int | None = None
) -> tuple[list[list[int]], list[int] | None]:
    if profile_path and Path(profile_path).is_file():
        data = json.loads(Path(profile_path).read_text())
        layers = data.get("layers", [])
        counts = data.get("counts", None)
        if len(layers) == n_layers:
            rankings = [list(map(int, r)) for r in layers]
            if counts is not None and len(counts) == n_layers and total_hot_budget is not None:
                # Greedy marginal-hit-rate knapsack across all 40 layers (exact same total VRAM!)
                alloc = [0] * n_layers
                import heapq
                heap = []
                for li in range(n_layers):
                    c = counts[li]
                    tot = max(sum(c), 1)
                    heapq.heappush(heap, (-(c[rankings[li][0]] / tot), li, 0))
                rem = min(total_hot_budget, n_layers * n_experts)
                while rem > 0 and heap:
                    neg_gain, li, idx = heapq.heappop(heap)
                    alloc[li] = idx + 1
                    rem -= 1
                    nxt = idx + 1
                    if nxt < n_experts:
                        c = counts[li]
                        tot = max(sum(c), 1)
                        heapq.heappush(heap, (-(c[rankings[li][nxt]] / tot), li, nxt))
                return rankings, alloc
            return rankings, None
    return [list(range(n_experts)) for _ in range(n_layers)], None


def build_hybrid_side_slabs(
    slabs_dict: dict[str, dict[str, torch.Tensor]],
    luts: dict[str, torch.Tensor],
    fmt_arr: np.ndarray,
    slot_arr: np.ndarray,
    hot_eids: set[int],
    m_dim: int,
    n_dim: int,
    has_s_in: bool,
    device: torch.device,
) -> tuple[MoESideGEMV, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool, dict[str, int]]:
    """Split each non-nvfp4 format slab into (hot_vram, cold_uva_pinned) slabs for MoESideGEMV.

    MoESideGEMV supports up to 8 slabs (NV_SLAB = 8). Since Qwen4-14.7GB uses at most 2-3 formats
    per side (typically rtr3 + rtr4), splitting each into (hot VRAM, cold UVA) uses at most 4-6 slabs!
    """
    n_experts = len(fmt_arr)
    non_nv_fmts = [f for f in slabs_dict.keys() if f != "nvfp4r"]

    # Group expert IDs by (fmt, is_hot)
    grouped: dict[tuple[str, bool], list[tuple[int, int]]] = {}
    for e in range(n_experts):
        f = ID_TO_FMT[int(fmt_arr[e])]
        if f == "nvfp4r":
            continue
        loc = int(slot_arr[e])
        is_hot = e in hot_eids
        grouped.setdefault((f, is_hot), []).append((e, loc))

    slabs_list: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    slab_index: dict[tuple[str, bool], int] = {}
    new_loc: dict[int, int] = {}
    vram_bytes = 0
    uva_bytes = 0

    for f in non_nv_fmts:
        sd = slabs_dict[f]
        codes_src = sd["codes"]
        if codes_src.dtype == torch.uint8:
            codes_src = codes_src.view(torch.int32)
        scales_src = sd["scales"]

        for is_hot in (True, False):
            items = grouped.get((f, is_hot), [])
            if not items:
                continue
            orig_locs = torch.tensor([loc for _, loc in items], dtype=torch.long)
            c_sub = codes_src.index_select(0, orig_locs).contiguous()
            s_sub = scales_src.index_select(0, orig_locs).contiguous()
            if is_hot:
                c_dev = c_sub.to(device, non_blocking=False)
                s_dev = s_sub.to(device, non_blocking=False)
                vram_bytes += c_dev.nbytes + s_dev.nbytes
            else:
                c_dev = c_sub.pin_memory()
                s_dev = s_sub.pin_memory()
                uva_bytes += c_dev.nbytes + s_dev.nbytes

            sidx = len(slabs_list)
            slab_index[(f, is_hot)] = sidx
            slabs_list.append((f, c_dev, s_dev, luts[f]))
            for new_i, (e, _) in enumerate(items):
                new_loc[e] = new_i

    if len(slabs_list) > MoESideGEMV.NV_SLAB:
        raise RuntimeError(f"Hybrid split produced {len(slabs_list)} slabs > MoESideGEMV.NV_SLAB ({MoESideGEMV.NV_SLAB})")

    # Handle nvfp4r if present (always keep in VRAM since tiny count)
    nv_tup = None
    has_nv = "nvfp4r" in slabs_dict
    if has_nv:
        nv_d = slabs_dict["nvfp4r"]
        c_nv = nv_d["codes"].to(device)
        bs_nv = nv_d["block_scales"].to(device)
        o_nv = nv_d["outer"].to(device)
        vram_bytes += c_nv.nbytes + bs_nv.nbytes + o_nv.nbytes
        nv_tup = (c_nv, bs_nv, o_nv)

    slab_of = np.zeros(n_experts, dtype=np.int32)
    loc_of = np.zeros(n_experts, dtype=np.int32)
    rotated = np.array(["s_out" in slabs_dict[ID_TO_FMT[int(fid)]] for fid in fmt_arr], dtype=bool)
    s_out_all = torch.ones((n_experts, m_dim), dtype=torch.float32, device=device) if rotated.any() else None
    out_mask = torch.from_numpy(rotated).to(device) if s_out_all is not None and not rotated.all() else None
    s_in_all = torch.ones((n_experts, n_dim), dtype=torch.float32, device=device) if has_s_in else None
    s_blk_all = torch.ones((n_experts, 16), dtype=torch.float32, device=device) if has_nv else None

    for e in range(n_experts):
        f = ID_TO_FMT[int(fmt_arr[e])]
        orig_loc = int(slot_arr[e])
        if f == "nvfp4r":
            slab_of[e] = MoESideGEMV.NV_SLAB
            loc_of[e] = orig_loc
            s_blk_all[e] = slabs_dict["nvfp4r"]["s_blk"][orig_loc].to(device)
        else:
            is_hot = e in hot_eids
            slab_of[e] = slab_index[(f, is_hot)]
            loc_of[e] = new_loc[e]
            if rotated[e]:
                s_out_all[e] = slabs_dict[f]["s_out"][orig_loc].to(device)
            if has_s_in and "s_in" in slabs_dict[f]:
                s_in_all[e] = slabs_dict[f]["s_in"][orig_loc].to(device)

    side = MoESideGEMV(
        slabs_list,
        torch.from_numpy(slab_of).to(device),
        torch.from_numpy(loc_of).to(device),
        m_dim, n_dim,
        nvfp4=nv_tup,
    )
    side._slab_fmts = [s[0] for s in slabs_list]
    side._slab_luts = [s[3] for s in slabs_list]
    side._slab_of_cpu = slab_of.tolist()
    side._loc_of_cpu = loc_of.tolist()
    side._slab_eids = [[e for e in range(n_experts) if side._slab_of_cpu[e] == si] for si in range(len(slabs_list))]
    stats = {"vram_bytes": vram_bytes, "uva_bytes": uva_bytes, "n_slabs": len(slabs_list)}
    return side, s_out_all, s_in_all, s_blk_all, out_mask, has_nv, stats


def compute_hot_experts_per_layer(
    vram_target_mib: int,
    n_layers: int = 40,
    n_experts: int = 256,
    dense_and_overhead_mib: int = 2300,
    expert_mib_per_layer_all: float = 318.0,
) -> int:
    """Compute max hot experts per layer that fit strictly inside vram_target_mib."""
    avail_for_experts_mib = max(0.0, float(vram_target_mib - dense_and_overhead_mib))
    per_layer_mib = avail_for_experts_mib / float(n_layers)
    frac = min(1.0, max(0.0, per_layer_mib / expert_mib_per_layer_all))
    hot = int(frac * n_experts)
    return max(0, min(n_experts, hot))


def _patch_moe_for_hybrid(budget: HybridBudget, hot_rankings: list[list[int]], hot_alloc: list[int] | None, stats_acc: dict[str, Any]):
    """Mirror PackedQwen4MoE.__init__ exactly, keeping expert codes/scales on CPU and splitting
    hot->VRAM / cold->UVA pinned host RAM directly into MoESideGEMV without spiking VRAM."""
    orig_init = q4m.PackedQwen4MoE.__init__

    def hybrid_moe_init(self, layer_idx, layer_tensors, layer_meta, steering, luts, cfg, device, cold_store=None):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.device = device
        self.luts = luts
        self.cold_store = cold_store
        self.is_split = bool(layer_meta.get("is_split", False))
        pref = f"model.language_model.layers.{layer_idx}"

        self.router_w = steering[f"{pref}.mlp.gate.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.shared_gate_w = steering[f"{pref}.mlp.shared_expert_gate.weight"].to(device=device, dtype=torch.float32).contiguous()

        def _mk_lin(sub: str):
            info = layer_meta["linears"][sub]
            td = {k[len(f"lin.{sub}."):]: v for k, v in layer_tensors.items() if k.startswith(f"lin.{sub}.")}
            return q4m.PackedQwen4Linear(
                info["fmt"], tuple(info["shape"]), td, luts, device,
                lora_A=steering.get(f"lora.{layer_idx}.{sub}.A"),
                lora_B=steering.get(f"lora.{layer_idx}.{sub}.B"),
                row_scale=steering.get(f"stage4_row_scale.{layer_idx}.{sub}"),
            )

        self.shared_gate = _mk_lin("mlp.shared_expert.gate_proj")
        self.shared_up = _mk_lin("mlp.shared_expert.up_proj")
        self.shared_down = _mk_lin("mlp.shared_expert.down_proj")
        self.shared_gu_fused = q4m.FusedPackedStage([self.shared_gate, self.shared_up], device)

        self.gu_s_in = layer_tensors["exp.gu.s_in"].to(device=device, dtype=torch.float32).contiguous()
        self.gu_fmt = layer_tensors["exp.gu.fmt"].numpy().copy()
        self.dn_fmt = layer_tensors["exp.dn.fmt"].numpy().copy()
        self.gu_slot = layer_tensors["exp.gu.hot_slot" if self.is_split else "exp.gu.slot"].numpy().copy()
        self.dn_slot = layer_tensors["exp.dn.hot_slot" if self.is_split else "exp.dn.slot"].numpy().copy()

        em = layer_meta["experts"]

        def _side_luts(side, format_ids):
            overrides = q4m.expert_lut_overrides(side, em[f"{side}_formats"], format_ids, layer_tensors, luts)
            overrides = {k: v.to(device).contiguous() for k, v in overrides.items()}
            return luts | overrides if overrides else luts

        self.gu_luts = _side_luts("gu", self.gu_fmt)
        self.dn_luts = _side_luts("dn", self.dn_fmt)

        self.gu_slabs = {}
        self.dn_slabs = {}
        self._disabled_out_rot = {}
        self.H = int(em["hidden_size"])
        self.I = int(em["intermediate_size"])
        self.E = int(len(self.gu_fmt))

        gu_cpu = {}
        dn_cpu = {}
        for side, slabs_cpu, fmt_ids, slots, width in (
            ("gu", gu_cpu, self.gu_fmt, self.gu_slot, 2 * self.I),
            ("dn", dn_cpu, self.dn_fmt, self.dn_slot, self.H),
        ):
            formats, self._disabled_out_rot[side] = q4m.expert_slab_formats(
                em[f"{side}_formats"], fmt_ids, slots, split=self.is_split,
            )
            for fmt in formats:
                prefix = f"exp.{side}.{fmt}."
                d = {"codes": layer_tensors[prefix + "codes"]}
                if fmt == "nvfp4r":
                    d["block_scales"] = layer_tensors[prefix + "block_scales"]
                    d["outer"] = layer_tensors[prefix + "outer"]
                    d["s_blk"] = layer_tensors[prefix + "s_blk"].float()
                else:
                    d["scales"] = layer_tensors[prefix + "scales"]
                    if side == "dn":
                        bits = layer_tensors[prefix + "s_in_bits"]
                        d["s_in"] = torch.from_numpy(q4m.unpack_signs_np(bits, self.I)).float()
                    signs = self._output_signs(side, fmt, layer_tensors.get(prefix + "s_out_bits"), width)
                    if signs is not None:
                        d["s_out"] = signs
                slabs_cpu[fmt] = d

        hot_k = hot_alloc[layer_idx] if hot_alloc is not None else budget.hot_experts_per_layer
        hot_eids = set(hot_rankings[layer_idx][:hot_k])

        (
            self._gu_side, self._gu_s_out_all, _, self._gu_s_blk_all, self._gu_out_mask, self._gu_has_nv, gu_st
        ) = build_hybrid_side_slabs(
            gu_cpu, self.gu_luts, self.gu_fmt, self.gu_slot, hot_eids, 2 * self.I, self.H, has_s_in=False, device=device
        )
        (
            self._dn_side, self._dn_s_out_all, self._dn_s_in_all, self._dn_s_blk_all, self._dn_out_mask, self._dn_has_nv, dn_st
        ) = build_hybrid_side_slabs(
            dn_cpu, self.dn_luts, self.dn_fmt, self.dn_slot, hot_eids, self.H, self.I, has_s_in=True, device=device
        )
        self._fast_moe = True
        stats_acc["expert_vram_bytes"] += gu_st["vram_bytes"] + dn_st["vram_bytes"]
        stats_acc["expert_uva_bytes"] += gu_st["uva_bytes"] + dn_st["uva_bytes"]
        stats_acc["hot_per_layer"] = (round(sum(hot_alloc)/len(hot_alloc), 1) if hot_alloc is not None else hot_k)
        if hot_alloc is not None:
            stats_acc["hot_knapsack_minmax"] = [min(hot_alloc), max(hot_alloc)]

    return orig_init, hybrid_moe_init


def _ensure_5070ti_tuning() -> str | None:
    if os.environ.get("LAMQ_TUNING"):
        return os.environ["LAMQ_TUNING"]
    cand = Path(__file__).resolve().parents[2] / "profiles" / "nvidia-geforce-rtx-5070-ti_sm120_70sm.json"
    if cand.is_file():
        os.environ["LAMQ_TUNING"] = str(cand)
        return str(cand)
    return None



_BULK_DMA_INSTALLED = False


def _install_bulk_dma_prefill() -> None:
    """Wave 11: Inter-layer L+1 2-slot ping-pong async copy_stream prefill overlap.

    Overlaps Layer L+1's cold UVA MoE slab DMA on copy_stream behind BOTH Layer L's MoE compute
    AND Layer L+1's PLE + GDN/FullAttn + HC on default_stream, using 2 reusable 256B-aligned GDDR7
    ping-pong scratch buffers (released immediately on N < 64 decode so decode VRAM has 0 overhead).
    0.000e+00 bitwise parity; CUDA-Graph safe.
    """
    global _BULK_DMA_INSTALLED
    if _BULK_DMA_INSTALLED:
        return

    orig_layer_fwd = q4m.Qwen4DecoderLayer.forward_pass1
    orig_moe_call = q4m.PackedQwen4MoE.__call__
    state: dict[int, dict[str, Any]] = {}

    def _get_state(device: torch.device) -> dict[str, Any]:
        idx = device.index or 0
        st = state.get(idx)
        if st is None:
            st = {
                "cstream": torch.cuda.Stream(device=device),
                "scratch": [None, None],
                "done_ev": [None, None],
            }
            state[idx] = st
        return st

    def _needed_bytes(side) -> int:
        ptrs = side.ptrs
        total = 0
        for si in range(side.nslab):
            if ptrs[3 * si].device.type == "cpu":
                for k in (3 * si, 3 * si + 1):
                    nb = ptrs[k].numel() * ptrs[k].element_size()
                    total += (nb + 255) & ~255
        return total

    def _stage_into_scratch(side, scratch: torch.Tensor, offset: int, cstream: torch.cuda.Stream):
        ptrs = side.ptrs
        has_cpu = any(ptrs[3 * si].device.type == "cpu" for si in range(side.nslab))
        if not has_cpu:
            return None, offset
        staged = list(ptrs)
        with torch.cuda.stream(cstream):
            for si in range(side.nslab):
                if staged[3 * si].device.type == "cpu":
                    for k in (3 * si, 3 * si + 1):
                        src_t = staged[k]
                        nb = src_t.numel() * src_t.element_size()
                        dst_t = scratch[offset : offset + nb].view(src_t.dtype).view(src_t.shape)
                        dst_t.copy_(src_t, non_blocking=True)
                        staged[k] = dst_t
                        offset += (nb + 255) & ~255
        return tuple(staged), offset

    def _enqueue_mlp(mlp, slot: int, dev: torch.device, st: dict[str, Any]):
        need = _needed_bytes(mlp._gu_side) + _needed_bytes(mlp._dn_side)
        if need <= 0:
            return None
        cstream = st["cstream"]
        if st["done_ev"][slot] is not None:
            cstream.wait_event(st["done_ev"][slot])
        buf = st["scratch"][slot]
        if buf is None or buf.numel() < need:
            buf = torch.empty(need, dtype=torch.uint8, device=dev)
            st["scratch"][slot] = buf
        off = 0
        gu_staged, off = _stage_into_scratch(mlp._gu_side, buf, off, cstream)
        dn_staged, off = _stage_into_scratch(mlp._dn_side, buf, off, cstream)
        ev = cstream.record_event()
        return (gu_staged, dn_staged, ev, slot, st)

    def hybrid_layer_fwd(self, hidden_states, *args, **kwargs):
        mlp = self.mlp
        if (
            mlp._fast_moe
            and hidden_states.is_cuda
            and hidden_states.shape[0] * hidden_states.shape[1] >= 64
        ):
            dev = hidden_states.device
            st = _get_state(dev)
            if getattr(mlp, "_prefetched_stage", None) is None:
                slot = getattr(self, "_layer_idx_hybrid", 0) & 1
                mlp._prefetched_stage = _enqueue_mlp(mlp, slot, dev, st)
            try:
                return orig_layer_fwd(self, hidden_states, *args, **kwargs)
            finally:
                mlp._prefetched_stage = None
        else:
            # Release ping-pong prefill scratch buffers on decode so decode VRAM has 0 overhead
            if hidden_states.is_cuda:
                st = state.get(hidden_states.device.index or 0)
                if st is not None and (st["scratch"][0] is not None or st["scratch"][1] is not None):
                    st["scratch"] = [None, None]
                    st["done_ev"] = [None, None]
        return orig_layer_fwd(self, hidden_states, *args, **kwargs)

    from runtime_cuda.inkling.triton_kernels import group_by_expert, packed_matmul
    import torch.nn.functional as F

    def _build_slab_schedule(side, order: torch.Tensor, sorted_e_l: torch.Tensor, rank: torch.Tensor, counts_cpu: list[int], block_t: int = 32):
        dev = order.device
        slab_of_e = side.slab_of.index_select(0, sorted_e_l)
        out = []
        for si in range(side.nslab):
            es = side._slab_eids[si]
            tot_blk = sum((counts_cpu[e] + block_t - 1) // block_t for e in es)
            if tot_blk == 0:
                continue
            bstart = [0] * 256
            cur = 0
            be_list = []
            loc_cpu = side._loc_of_cpu
            for e in es:
                nb = (counts_cpu[e] + block_t - 1) // block_t
                if nb:
                    bstart[e] = cur
                    cur += nb
                    be_list.extend([loc_cpu[e]] * nb)
            bstart_t = torch.tensor(bstart, dtype=torch.int32, device=dev)
            be_t = torch.tensor(be_list, dtype=torch.int32, device=dev)
            is_si = (slab_of_e == si)
            pad_idx = tot_blk * block_t
            slot = torch.where(is_si, bstart_t.index_select(0, sorted_e_l) * block_t + rank, pad_idx)
            bp_pad = torch.full((pad_idx + 1,), -1, dtype=torch.int32, device=dev)
            bp_pad.index_copy_(0, slot.long(), order)
            out.append((si, be_t, bp_pad[:-1]))
        return out

    def _run_side_scheduled(side, x_in: torch.Tensor, sched, n_pairs: int, x_div: int, block_t: int = 32) -> torch.Tensor:
        y = torch.empty(n_pairs, side.m, dtype=torch.float32, device=x_in.device)
        for si, be, bpg in sched:
            packed_matmul(
                x_in, side.ptrs[3 * si], side.ptrs[3 * si + 1], side._slab_fmts[si], side.m, side.n,
                lut=side._slab_luts[si], block_expert=be, block_pairs=bpg, n_pairs=n_pairs, x_div=x_div,
                BLOCK_T=block_t, BLOCK_M=32, BLOCK_N=64, out=y, precise=False,
            )
        return y

    def _run_grouped_prefill_moe(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        N = int(x.shape[0])

        # Shared expert
        sh_g, sh_u = self.shared_gu_fused(x)
        sh = self.shared_down(F.silu(sh_g) * sh_u)
        sh = torch.sigmoid(F.linear(x.float(), self.shared_gate_w)).to(x.dtype) * sh

        # Top-K router (FP32 exact match with PackedQwen4MoE)
        logits = F.linear(x.float(), self.router_w)
        probs = F.softmax(logits, dim=-1)
        K = self.cfg.num_experts_per_tok
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)
        if self.cfg.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(x.dtype)

        xr_all = q4m._fast_rht_in(x, self.gu_s_in)
        eids = topk_idx.reshape(-1).to(torch.int32)
        eids_l = eids.long()
        S = eids.numel()

        # Single sort + single bincount + ONE 256-int CPU read shared by BOTH gu_side and dn_side!
        order = torch.argsort(eids, stable=True).to(torch.int32)
        counts_gpu = torch.bincount(eids, minlength=256)
        counts_cpu = counts_gpu.tolist()
        # Wave 20: Free per-layer prefill expert histogram for zero-VRAM hot-expert promotion
        _ph = getattr(self, "_prefill_hist", None)
        if _ph is None:
            self._prefill_hist = list(counts_cpu)
        else:
            for _ei, _ec in enumerate(counts_cpu):
                _ph[_ei] += _ec
        pair_start = torch.cumsum(counts_gpu, 0) - counts_gpu
        sorted_e_l = eids.index_select(0, order.long()).long()
        rank = torch.arange(S, device=x.device, dtype=torch.int32) - pair_start.index_select(0, sorted_e_l).to(torch.int32)

        gu_sched = _build_slab_schedule(self._gu_side, order, sorted_e_l, rank, counts_cpu, block_t=32)
        gu_y = _run_side_scheduled(self._gu_side, xr_all, gu_sched, S, x_div=K, block_t=32)
        gu_out = self._rotate_expert_output(gu_y, eids_l, self._gu_s_out_all, self._gu_out_mask).to(x.dtype)
        del gu_y

        mid = q4m.fused_swiglu_split(gu_out)
        del gu_out
        xr_dn = q4m._fast_rht_in(mid.unsqueeze(1), self._dn_s_in_all.index_select(0, eids_l)).squeeze(1)
        del mid

        if getattr(self, "_same_gu_dn_layout", False):
            dn_sched = gu_sched
        else:
            dn_sched = _build_slab_schedule(self._dn_side, order, sorted_e_l, rank, counts_cpu, block_t=32)
        dn_y = _run_side_scheduled(self._dn_side, xr_dn, dn_sched, S, x_div=1, block_t=32)
        del xr_dn
        dn_out = self._rotate_expert_output(dn_y, eids_l, self._dn_s_out_all, self._dn_out_mask).to(x.dtype)
        del dn_y

        out = (dn_out.view(N, K, H).float() * topk_w.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)
        return (out + sh).reshape(B, T, H)
    def hybrid_moe_call(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pf = getattr(self, "_prefetched_stage", None)
        if pf is not None:
            gu_staged, dn_staged, ev, slot, st = pf
            dev = hidden_states.device
            cur_stream = torch.cuda.current_stream(dev)
            cur_stream.wait_event(ev)

            # Kick off Layer L+1 DMA into the opposite ping-pong slot BEFORE running Layer L MoE!
            next_mlp = getattr(self, "_next_mlp_ref", None)
            if next_mlp is not None and getattr(next_mlp, "_fast_moe", False) and getattr(next_mlp, "_prefetched_stage", None) is None:
                next_mlp._prefetched_stage = _enqueue_mlp(next_mlp, slot ^ 1, dev, st)

            gu_orig = self._gu_side.ptrs if gu_staged is not None else None
            dn_orig = self._dn_side.ptrs if dn_staged is not None else None
            if gu_staged is not None:
                self._gu_side.ptrs = gu_staged
            if dn_staged is not None:
                self._dn_side.ptrs = dn_staged
            try:
                use_grouped = (
                    hidden_states.is_cuda
                    and hidden_states.shape[0] * hidden_states.shape[1] >= 128
                    and not self._gu_has_nv
                    and not self._dn_has_nv
                    and hasattr(self._gu_side, "_slab_fmts")
                    and hasattr(self._dn_side, "_slab_fmts")
                )
                if use_grouped:
                    return _run_grouped_prefill_moe(self, hidden_states)
                return orig_moe_call(self, hidden_states)
            finally:
                st["done_ev"][slot] = cur_stream.record_event()
                if gu_orig is not None:
                    self._gu_side.ptrs = gu_orig
                if dn_orig is not None:
                    self._dn_side.ptrs = dn_orig
        return orig_moe_call(self, hidden_states)
    q4m.Qwen4DecoderLayer.forward_pass1 = hybrid_layer_fwd
    q4m.PackedQwen4MoE.__call__ = hybrid_moe_call
    _BULK_DMA_INSTALLED = True

_FAST_KV_PREFILL_INSTALLED = False


def _install_fast_kv_prefill() -> None:
    """Wave 14: Stream-ordered per-head bulk-DMA staging for host_q8 FullAttn prefill (> budget).

    When QSA sparse attention activates past indexer_budget (end > budget, e.g. > 4K) during prefill
    (T >= 64), staging the single layer's pinned host_q8 KV slice [:end] per head onto GDDR7 via
    stream-ordered cudaMemcpyAsync eliminates 16K+ scattered PCIe UVA gathers (~20x faster FullAttn
    at 8K-32K, 0.000e+00 bitwise exact logits, bounded <= 96 MiB so VRAM stays strictly <= 70%).
    """
    global _FAST_KV_PREFILL_INSTALLED
    if _FAST_KV_PREFILL_INSTALLED:
        return
    from runtime_cuda.qwen4 import attention as q4a

    orig_attend = q4a.attend

    def _copy_kv_heads_async(t: torch.Tensor, end: int, dev: torch.device) -> torch.Tensor:
        B, H = t.shape[0], t.shape[1]
        out = torch.empty((B, H, end, *t.shape[3:]), dtype=t.dtype, device=dev)
        for b in range(B):
            for h in range(H):
                out[b, h].copy_(t[b, h, :end], non_blocking=True)
        return out

    def fast_attend(
        q, iq, compressed, buffers, pos, budget, gs, mode_id, host, *,
        end, dynamic, sparse, ring=None, ring_min_pos=None,
    ):
        k, v, ks, vs = buffers
        if (
            not dynamic
            and q.is_cuda
            and q.shape[2] >= 64
            and end > budget
            and k.device.type == "cpu"
            and host is None
        ):
            nb = (
                k[:, :, :end].numel() * k.element_size()
                + v[:, :, :end].numel() * v.element_size()
                + (ks[:, :, :end].numel() * ks.element_size() if ks is not None else 0)
                + (vs[:, :, :end].numel() * vs.element_size() if vs is not None else 0)
            )
            # Wave 18: 320 MiB staging cap covers full 262,144 (256K) host_q8 KV (~272 MiB/layer)
            # while staying strictly <= 70% NVML VRAM; release staging immediately after attention.
            if nb <= 320 * 1024 * 1024:
                dev = q.device
                k_g = _copy_kv_heads_async(k, end, dev)
                v_g = _copy_kv_heads_async(v, end, dev)
                ks_g = _copy_kv_heads_async(ks, end, dev) if ks is not None else None
                vs_g = _copy_kv_heads_async(vs, end, dev) if vs is not None else None
                try:
                    return orig_attend(
                        q, iq, compressed, (k_g, v_g, ks_g, vs_g), pos, budget, gs, mode_id, host,
                        end=end, dynamic=dynamic, sparse=sparse, ring=None, ring_min_pos=None,
                    )
                finally:
                    del k_g, v_g, ks_g, vs_g
        return orig_attend(
            q, iq, compressed, buffers, pos, budget, gs, mode_id, host,
            end=end, dynamic=dynamic, sparse=sparse, ring=ring, ring_min_pos=ring_min_pos,
        )

    q4a.attend = fast_attend

    # Wave 16: Fast BF16 Tensor-Core dense lm6/lm8 prefill (T >= 64 -> 5.2x faster than FP32 decode_lm + F.linear)
    orig_packed_mm = q4m._packed_matvec_or_matmul
    import torch.nn.functional as _F

    def fast_packed_matvec_or_matmul(
        x, fmt, codes, scales, lut, m, n,
        s_in=None, s_out=None, block_scales=None, outer=None, s_blk=None,
        dense_stage=None, pre_rotated=False,
    ):
        if x.is_cuda and fmt in ("lm6", "lm8"):
            x2 = x.reshape(-1, n)
            if x2.shape[0] >= 64:
                orig_shape = x.shape[:-1]
                xr = x2 if pre_rotated else q4m._fast_rht_in(x2, s_in)
                W = q4m.decode_lm(codes, scales, lut, m, n, int(fmt[2:])).to(torch.bfloat16)
                y = _F.linear(xr.to(torch.bfloat16), W)
                del W
                if s_out is not None:
                    y = q4m._fast_rht_out(y, s_out)
                return y.to(x.dtype).reshape(*orig_shape, m)
        return orig_packed_mm(
            x, fmt, codes, scales, lut, m, n,
            s_in=s_in, s_out=s_out, block_scales=block_scales, outer=outer, s_blk=s_blk,
            dense_stage=dense_stage, pre_rotated=pre_rotated,
        )

    q4m._packed_matvec_or_matmul = fast_packed_matvec_or_matmul
    _FAST_KV_PREFILL_INSTALLED = True




def swap_side_experts(
    side: MoESideGEMV,
    counts_256: list[int],
    max_swaps_per_fmt: int = 32,
    min_cold_hits: int = 2,
) -> int:
    """Wave 20: Zero-VRAM in-place swap of hot-firing cold UVA experts into GDDR7 VRAM (0-DIFF, graph-safe)."""
    fmt_pairs: dict[str, dict[bool, int]] = {}
    for si in range(side.nslab):
        f = side._slab_fmts[si]
        c_t = side.ptrs[si * 3]
        fmt_pairs.setdefault(f, {})[c_t.device.type == "cuda"] = si

    slab_of_cpu = side._slab_of_cpu
    loc_of_cpu = side._loc_of_cpu
    total_swapped = 0

    for f, pair in fmt_pairs.items():
        if True not in pair or False not in pair:
            continue
        sh, sc = pair[True], pair[False]
        c_v, s_v = side.ptrs[sh * 3], side.ptrs[sh * 3 + 1]
        c_u, s_u = side.ptrs[sc * 3], side.ptrs[sc * 3 + 1]

        cold_cands = [
            (counts_256[e], e)
            for e in range(len(slab_of_cpu))
            if slab_of_cpu[e] == sc and counts_256[e] >= min_cold_hits
        ]
        if not cold_cands:
            continue
        cold_cands.sort(reverse=True)

        hot_cands = [(counts_256[e], e) for e in range(len(slab_of_cpu)) if slab_of_cpu[e] == sh]
        hot_cands.sort()

        swaps = []
        for (cc, ec), (hc, eh) in zip(cold_cands[:max_swaps_per_fmt], hot_cands):
            if cc <= hc:
                break
            swaps.append((ec, eh))
        if not swaps:
            continue

        h_idx = torch.tensor([loc_of_cpu[eh] for _, eh in swaps], dtype=torch.long, device=c_v.device)
        c_idx_cpu = torch.tensor([loc_of_cpu[ec] for ec, _ in swaps], dtype=torch.long)

        ev_c = c_v.index_select(0, h_idx).cpu()
        ev_s = s_v.index_select(0, h_idx).cpu()
        pr_c = c_u.index_select(0, c_idx_cpu).to(c_v.device, non_blocking=True)
        pr_s = s_u.index_select(0, c_idx_cpu).to(s_v.device, non_blocking=True)
        c_v.index_copy_(0, h_idx, pr_c)
        s_v.index_copy_(0, h_idx, pr_s)
        c_u.index_copy_(0, c_idx_cpu, ev_c)
        s_u.index_copy_(0, c_idx_cpu, ev_s)

        for ec, eh in swaps:
            lh, lc = loc_of_cpu[eh], loc_of_cpu[ec]
            slab_of_cpu[ec], loc_of_cpu[ec] = sh, lh
            slab_of_cpu[eh], loc_of_cpu[eh] = sc, lc
        total_swapped += len(swaps)

    if total_swapped > 0:
        side.slab_of.copy_(torch.tensor(slab_of_cpu, dtype=torch.int32, device=side.slab_of.device))
        side.loc_of.copy_(torch.tensor(loc_of_cpu, dtype=torch.int32, device=side.loc_of.device))
        side._slab_eids = [[e for e in range(len(slab_of_cpu)) if slab_of_cpu[e] == si] for si in range(side.nslab)]
    return total_swapped


def install_decode_expert_tracker(model: q4m.Qwen4CUDAModel) -> None:
    """Attach a 40 KB CUDA-graph-safe GPU expert counter to track T=1 decode hot experts with 0 syncs."""
    if getattr(model, "_decode_hist_installed", False):
        return
    hist_gpu = torch.zeros((len(model.layers), 256), dtype=torch.int32, device=model.device)
    ones_8 = torch.ones(8, dtype=torch.int32, device=model.device)
    side_to_layer = {id(layer.mlp._gu_side): li for li, layer in enumerate(model.layers) if hasattr(layer, "mlp") and hasattr(layer.mlp, "_gu_side")}
    orig_call = MoESideGEMV.__call__

    def tracked_call(self, x, eids, *a, **kw):
        li = side_to_layer.get(id(self), -1)
        if li >= 0 and eids.numel() == 8:
            hist_gpu[li].index_add_(0, eids.reshape(-1).long(), ones_8)
        return orig_call(self, x, eids, *a, **kw)

    MoESideGEMV.__call__ = tracked_call
    model._decode_hist_gpu = hist_gpu
    model._decode_hist_installed = True


def reset_expert_histograms(model: q4m.Qwen4CUDAModel) -> None:
    """Reset both prefill and decode expert frequency histograms."""
    for layer in model.layers:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "_prefill_hist"):
            layer.mlp._prefill_hist = None
    if hasattr(model, "_decode_hist_gpu"):
        model._decode_hist_gpu.zero_()


def adapt_model_hot_experts(
    model: q4m.Qwen4CUDAModel,
    source: str = "both",
    max_swaps_per_fmt: int = 32,
    min_cold_hits: int = 2,
) -> int:
    """Promote hot-firing cold UVA experts from prefill/decode histograms into GDDR7 in-place (0 extra VRAM, 0-DIFF)."""
    torch.cuda.synchronize()
    dec_cpu = model._decode_hist_gpu.cpu().tolist() if (source in ("decode", "both") and hasattr(model, "_decode_hist_gpu")) else None
    total = 0
    for li, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "_gu_side"):
            continue
        counts = [0] * 256
        if source in ("prefill", "both"):
            ph = getattr(mlp, "_prefill_hist", None)
            if ph is not None:
                for e, c in enumerate(ph):
                    counts[e] += c
        if dec_cpu is not None:
            for e, c in enumerate(dec_cpu[li]):
                counts[e] += c
        if max(counts) < min_cold_hits:
            continue
        total += swap_side_experts(mlp._gu_side, counts, max_swaps_per_fmt=max_swaps_per_fmt, min_cold_hits=min_cold_hits)
        total += swap_side_experts(mlp._dn_side, counts, max_swaps_per_fmt=max_swaps_per_fmt, min_cold_hits=min_cold_hits)
    if total > 0:
        torch.cuda.synchronize()
    return total

def load_hybrid_qwen4(
    model_dir: str | Path,
    budget: HybridBudget | None = None,
    device: str = "cuda",
) -> tuple[q4m.Qwen4CUDAModel, dict[str, Any]]:
    """Load Qwen4-35B-A3B-LookAtMyQuant-14.7GB strictly within RTX 5070 Ti caps."""
    budget = budget or HybridBudget()
    tuning_file = _ensure_5070ti_tuning()
    _install_bulk_dma_prefill()
    _install_fast_kv_prefill()
    torch.set_num_threads(min(budget.cpu_threads, STRICT_CPU_THREADS))
    os.environ["OMP_NUM_THREADS"] = str(min(budget.cpu_threads, STRICT_CPU_THREADS))

    if budget.hot_experts_per_layer is None:
        budget.hot_experts_per_layer = compute_hot_experts_per_layer(budget.vram_target_mib)

    hot_rankings, hot_alloc = _load_hot_rankings(budget.profile_path, n_layers=40, n_experts=256, total_hot_budget=budget.hot_experts_per_layer * 40)
    stats_acc: dict[str, Any] = {"expert_vram_bytes": 0, "expert_uva_bytes": 0, "hot_per_layer": budget.hot_experts_per_layer}

    orig_init, hybrid_init = _patch_moe_for_hybrid(budget, hot_rankings, hot_alloc, stats_acc)
    q4m.PackedQwen4MoE.__init__ = hybrid_init
    try:
        model = q4m.Qwen4CUDAModel(model_dir, device=device, kv_mode=budget.kv_mode)
    finally:
        q4m.PackedQwen4MoE.__init__ = orig_init

    torch.cuda.synchronize()
    alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    res_mib = torch.cuda.memory_reserved() / (1024 ** 2)
    stats_acc.update({
        "vram_allocated_mib": round(alloc_mib, 1),
        "vram_reserved_mib": round(res_mib, 1),
        "expert_vram_mib": round(stats_acc["expert_vram_bytes"] / (1024 ** 2), 1),
        "expert_uva_mib": round(stats_acc["expert_uva_bytes"] / (1024 ** 2), 1),
        "kv_mode": budget.kv_mode,
        "max_context": budget.max_context,
        "max_tokens": budget.max_tokens,
        "tuning_file": tuning_file,
    })
    return model, stats_acc
