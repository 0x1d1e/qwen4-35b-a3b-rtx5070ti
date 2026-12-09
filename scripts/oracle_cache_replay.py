#!/usr/bin/env python3
"""Wave 76: Exact Belady/Oracle & Budgeted-Swap Expert Cache Replay from BW_TRACE_ROUTES."""
import argparse
import bisect
import heapq
import struct
from collections import defaultdict

NUM_LAYERS = 40
NUM_EXPERTS = 256
EXP_BLOB_MIB = 1.6875  # ~1.69 MiB Q4_K expert blob


def load_trace(path: str):
    steps = []
    with open(path, "rb") as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            step_id, layer, B = struct.unpack("<III", hdr)
            raw = f.read(B * 8)
            if len(raw) < B * 8:
                break
            steps.append((step_id, layer, B, set(raw)))
    return steps


def prepare_trace(steps):
    occ = defaultdict(list)
    step_events = defaultdict(lambda: defaultdict(set))
    max_step = 0
    for step_id, layer, B, eids in steps:
        max_step = max(max_step, step_id)
        for e in eids:
            g = layer * NUM_EXPERTS + e
            step_events[step_id][layer].add(e)
            occ[g].append(step_id)
    for g in occ:
        occ[g] = sorted(set(occ[g]))
    return occ, step_events, max_step + 1


def simulate(occ, step_events, total_steps: int, vram_slots: int, ddr5_slots: int,
             avg_accept: float, max_swaps_per_64: int = -1):
    def next_use(g: int, cur_step: int) -> int:
        lst = occ.get(g)
        if not lst:
            return 10**9
        idx = bisect.bisect_right(lst, cur_step)
        return lst[idx] if idx < len(lst) else 10**9

    # Warm start with earliest-used experts in trace (oracle initial placement)
    all_exps = sorted(occ.keys(), key=lambda g: occ[g][0])
    vram_set = set(all_exps[:vram_slots])
    ddr5_set = set(all_exps[vram_slots:vram_slots + ddr5_slots])

    vram_heap = [(-next_use(g, -1), g) for g in vram_set]
    heapq.heapify(vram_heap)
    ddr5_heap = [(-next_use(g, -1), g) for g in ddr5_set]
    heapq.heapify(ddr5_heap)

    def pop_farthest(h, active_set, cur_s):
        while h:
            neg_nu, vg = heapq.heappop(h)
            if vg not in active_set:
                continue
            real_nu = next_use(vg, cur_s)
            if -neg_nu != real_nu:
                heapq.heappush(h, (-real_nu, vg))
                continue
            return vg, real_nu
        return None, 10**9

    cold_ddr5_unique = 0
    cold_nvme_unique = 0
    swaps_done = 0
    pending_promote = set()

    for s in range(total_steps):
        for layer, eids in step_events[s].items():
            for e in eids:
                g = layer * NUM_EXPERTS + e
                if g in vram_set:
                    heapq.heappush(vram_heap, (-next_use(g, s), g))
                    continue
                if g in ddr5_set:
                    cold_ddr5_unique += 1
                    heapq.heappush(ddr5_heap, (-next_use(g, s), g))
                else:
                    cold_nvme_unique += 1
                    if ddr5_slots > 0:
                        if len(ddr5_set) >= ddr5_slots:
                            vg, _ = pop_farthest(ddr5_heap, ddr5_set, s)
                            if vg is not None:
                                ddr5_set.remove(vg)
                        ddr5_set.add(g)
                        heapq.heappush(ddr5_heap, (-next_use(g, s), g))

                if max_swaps_per_64 < 0:
                    # Unbounded Belady oracle
                    nu_g = next_use(g, s)
                    if vram_slots > 0:
                        if len(vram_set) < vram_slots:
                            vram_set.add(g)
                            heapq.heappush(vram_heap, (-nu_g, g))
                            ddr5_set.discard(g)
                        else:
                            vg, real_nu = pop_farthest(vram_heap, vram_set, s)
                            if vg is not None and nu_g < real_nu:
                                vram_set.remove(vg)
                                vram_set.add(g)
                                heapq.heappush(vram_heap, (-nu_g, g))
                                ddr5_set.discard(g)
                                if ddr5_slots > 0:
                                    ddr5_set.add(vg)
                                    heapq.heappush(ddr5_heap, (-real_nu, vg))
                                swaps_done += 1
                            elif vg is not None:
                                heapq.heappush(vram_heap, (-real_nu, vg))
                else:
                    pending_promote.add(g)

        if max_swaps_per_64 > 0 and (s == 16 or (s > 0 and s % 64 == 0)) and pending_promote:
            cands = sorted(((next_use(g, s), g) for g in pending_promote if g not in vram_set))
            pending_promote.clear()
            for nu_g, g in cands[:max_swaps_per_64]:
                vg, real_nu = pop_farthest(vram_heap, vram_set, s)
                if vg is not None and nu_g < real_nu:
                    vram_set.remove(vg)
                    vram_set.add(g)
                    heapq.heappush(vram_heap, (-nu_g, g))
                    ddr5_set.discard(g)
                    if ddr5_slots > 0:
                        ddr5_set.add(vg)
                        heapq.heappush(ddr5_heap, (-real_nu, vg))
                    swaps_done += 1
                elif vg is not None:
                    heapq.heappush(vram_heap, (-real_nu, vg))
                    break

    est_tokens = max(1.0, total_steps * avg_accept)
    total_cold = cold_ddr5_unique + cold_nvme_unique
    return {
        "policy": "belady_unbounded" if max_swaps_per_64 < 0 else f"belady_budget_{max_swaps_per_64}_per_64",
        "steps": total_steps,
        "est_tokens": round(est_tokens, 1),
        "swaps": swaps_done,
        "cold_ddr5_unique": cold_ddr5_unique,
        "cold_nvme_unique": cold_nvme_unique,
        "total_cold_mib_per_tok": round((total_cold * EXP_BLOB_MIB) / est_tokens, 2),
        "nvme_miss_mib_per_tok": round((cold_nvme_unique * EXP_BLOB_MIB) / est_tokens, 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--vram-slots", type=int, default=4280)
    ap.add_argument("--ddr5-slots", type=int, default=4629)
    ap.add_argument("--avg-accept", type=float, default=3.3)
    args = ap.parse_args()
    steps = load_trace(args.trace)
    occ, step_events, n_steps = prepare_trace(steps)
    for cap in [0, 8, 32, -1]:
        print(simulate(occ, step_events, n_steps, args.vram_slots, args.ddr5_slots, args.avg_accept, cap))
