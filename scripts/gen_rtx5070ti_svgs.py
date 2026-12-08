#!/usr/bin/env python3
"""Generate the two research figures from the named JSON receipts (stdlib only)."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

def load(name):
    return json.loads((ROOT / "benchmarks" / (name + ".json")).read_text())

def label(x, y, value, size=13, color="#334155", anchor="start", weight="400"):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>'

def rect(x, y, w, h, color):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" fill="{color}"/>'

def line(x1, y1, x2, y2, color="#dbe3ec"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}"/>'

def start(w, h, title, desc):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc" font-family="system-ui,sans-serif">',
            f'<title id="title">{escape(title)}</title>', f'<desc id="desc">{escape(desc)}</desc>',
            f'<rect width="{w}" height="{h}" rx="12" fill="#f8fafc"/>',
            label(24, 32, title, 20, "#0f172a", weight="700")]

def save(name, parts):
    (ASSETS / name).write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")

runs = load("wave42_qwen4_fast_sm120_moe_128k")["runs"]
p = start(760, 320, "Speculation is workload-dependent", "Wave 42, 131072 allocated context tokens; decode tokens per second.")
p += [label(24, 54, "Wave 42 | 128 Ki allocated context | decode tok/s"),
      rect(24, 68, 12, 12, "#0f766e"), label(43, 79, "DFlash2"),
      rect(135, 68, 12, 12, "#64748b"), label(154, 79, "Hybrid-copy")]
for tick in range(0, 501, 100):
    x = 178 + tick * 0.99
    p += [line(x, 96, x, 282), label(x, 301, tick, anchor="middle")]
for i, (key, name) in enumerate([("rust_1k", "Rust / 1K"), ("code_edit_1k", "Code edit / 1K"), ("sustained_2k", "Sustained / 2K")]):
    y = 105 + i * 61
    p.append(label(24, y + 25, name, 14, "#0f172a", weight="600"))
    for j, (mode, color) in enumerate([("dflash2", "#0f766e"), ("hybrid_copy", "#64748b")]):
        v = runs[key + "_" + mode]["dec_tps"]
        yy = y + j * 21
        p += [rect(178, yy, v * 0.99, 16, color), label(184 + v * 0.99, yy + 12, f"{v:.1f}", 12)]
save("workloads.svg", p)

cases = list(load("wave45_qwen4_fast_niah_128k")["cases"].values()) + [load("wave46_qwen4_fast_256k")["niah_248k"]]
p = start(760, 422, "Occupied context: retrieval is not sustained generation", "Separate prefill and short-response decode scales; 120 Ki receipt has truncated output.")
p += [label(24, 54, "Wave 45–46 | actual prompt tokens | one recorded needle response per point")]
for y, metric, vmax, ticks, color, title in [
    (90, "pf_tps", 6000, [0, 2000, 4000, 6000], "#0f766e", "Prefill tok/s"),
    (245, "dec_tps", 300, [0, 100, 200, 300], "#2563eb", "Short-response decode tok/s")]:
    p.append(label(24, y - 12, title, 14, "#0f172a", weight="600"))
    for tick in ticks:
        yy = y + 105 - tick / vmax * 105
        p += [line(100, yy, 726, yy), label(90, yy + 4, tick, 11, anchor="end")]
    for c in cases:
        k = c["prompt_tokens"] / 1024
        x = 100 + k / 256 * 626
        yy = y + 105 - c[metric] / vmax * 105
        incomplete = k == 120
        fill = "#f8fafc" if incomplete else color
        p.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="5" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        p.append(label(x, yy - 9, f'{c[metric]:.1f}', 10, anchor="middle"))
for k in (8, 32, 64, 96, 120, 248):
    p.append(label(100 + k / 256 * 626, 370, f"{k}K", 11, anchor="middle"))
p += [label(24, 393, "Hollow marker: 120K PASS flag, stored response truncated.", 12),
      label(24, 410, "248K case: nine generated tokens; not a sustained decode measurement.", 12)]
save("occupied-context.svg", p)
