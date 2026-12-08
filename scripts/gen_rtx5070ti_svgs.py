#!/usr/bin/env python3
"""Generate dark/light adaptive SVG benchmark charts from measured RTX 5070 Ti runs."""
from pathlib import Path

ASSETS = Path("/home/kosal/qwen4-35b-a3b-rtx5070ti/assets")
ASSETS.mkdir(parents=True, exist_ok=True)

THEMES = {
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "accent": "#58a6ff",
        "accent2": "#3fb950",
        "sub10g": "#d2a8ff",
        "comp": "#6e7681",
        "base": "#484f58",
    },
    "light": {
        "bg": "#ffffff",
        "card": "#f6f8fa",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#57606a",
        "grid": "#eaeef2",
        "accent": "#0969da",
        "accent2": "#1a7f37",
        "sub10g": "#8250df",
        "comp": "#8c959f",
        "base": "#afb8c1",
    },
}

BARS = [
    ("Basalt v0.7.1 NVFP4 (256K, ~14.3 GiB + 8G RAM)", 348.20, 253.90, "comp"),
    ("Centurion Flagship + DF2 (256K, ~11.1 GiB)", 323.16, 230.59, "accent"),
    ("Centurion GSQ-RCO + DF2 (256K, ~13.6 GiB)", 310.58, 224.56, "accent2"),
    ("Centurion Strict <10GB (-ncmoe 3, 256K, ~9.9 GiB)", 226.15, 148.18, "sub10g"),
    ("Strata 0.1.75.1 Q4_K_M + MTP (16K, ~13.6 GiB)", 140.30, 123.70, "comp"),
    ("llama.cpp Q4_K_M baseline (128K, ~13.9 GiB)", 69.48, 71.01, "base"),
]

PROGRESSION = [
    ("Base Q4_K_M", 69.48),
    ("NVFP4+Q2K", 138.39),
    ("+DF2 SM120", 198.82),
    ("L4-Fast", 201.89),
    ("GSQ+MTP", 230.09),
    ("+MMID=0 -bs", 246.85),
    ("+FlashHead", 259.76),
    ("Sub10G+FH32", 270.62),
    ("DF2 hc_mix", 323.16),
]

def make_bench_svg(mode: str) -> str:
    t = THEMES[mode]
    W, H = 920, 390
    x0, bar_max = 405, 450
    vmax = 380.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'<text x="24" y="34" fill="{t["text"]}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="16" font-weight="700">Qwen4-35B-A3B Decode Throughput on RTX 5070 Ti 16GB (temp=0, 1K tokens)</text>',
        f'<text x="24" y="54" fill="{t["muted"]}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="12">Solid bar: CODE_EDIT_1K tok/s  |  Lower bar: RUST_1K tok/s  |  Process VRAM excludes ~1.27 GiB WSL2 desktop</text>',
    ]
    # Grid lines
    for tick in [0, 100, 200, 300, 380]:
        gx = x0 + (tick / vmax) * bar_max
        lines.append(f'<line x1="{gx:.1f}" y1="72" x2="{gx:.1f}" y2="352" stroke="{t["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="370" text-anchor="middle" fill="{t["muted"]}" font-family="ui-monospace,SFMono-Regular,monospace" font-size="11">{tick}</text>')

    y = 84
    for label, edit_tps, rust_tps, col_key in BARS:
        col = t[col_key]
        w_edit = (edit_tps / vmax) * bar_max
        w_rust = (rust_tps / vmax) * bar_max
        lines.append(f'<text x="{x0 - 12}" y="{y + 15}" text-anchor="end" fill="{t["text"]}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="12" font-weight="600">{label.replace("<", "&lt;")}</text>')
        lines.append(f'<rect x="{x0}" y="{y}" width="{w_edit:.1f}" height="15" rx="3" fill="{col}"/>')
        lines.append(f'<text x="{x0 + w_edit + 7:.1f}" y="{y + 12}" fill="{t["text"]}" font-family="ui-monospace,SFMono-Regular,monospace" font-size="11" font-weight="700">{edit_tps:.1f}</text>')
        lines.append(f'<rect x="{x0}" y="{y + 18}" width="{w_rust:.1f}" height="11" rx="3" fill="{col}" fill-opacity="0.48"/>')
        lines.append(f'<text x="{x0 + w_rust + 7:.1f}" y="{y + 27}" fill="{t["muted"]}" font-family="ui-monospace,SFMono-Regular,monospace" font-size="10.5">{rust_tps:.1f}</text>')
        y += 45

    lines.append('</svg>')
    return "\n".join(lines)

def make_prog_svg(mode: str) -> str:
    t = THEMES[mode]
    W, H = 900, 260
    x0, x1, y0, y1 = 92, 830, 58, 210
    vmax = 340.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'<text x="24" y="32" fill="{t["text"]}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="15" font-weight="700">Engineering Progression: 69.5 &#8594; 323.2 tok/s (CODE_EDIT_1K, 4.65x Speedup)</text>',
    ]
    for tick in [0, 100, 200, 300]:
        gy = y1 - (tick / vmax) * (y1 - y0)
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        lines.append(f'<text x="{x0 - 18}" y="{gy + 4:.1f}" text-anchor="end" fill="{t["muted"]}" font-family="ui-monospace,SFMono-Regular,monospace" font-size="11">{tick}</text>')

    pts = []
    step = (x1 - x0) / (len(PROGRESSION) - 1)
    for i, (lbl, val) in enumerate(PROGRESSION):
        px = x0 + i * step
        py = y1 - (val / vmax) * (y1 - y0)
        pts.append((px, py, lbl, val))

    poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
    area = f"{x0:.1f},{y1:.1f} {poly} {x1:.1f},{y1:.1f}"
    lines.append(f'<polygon points="{area}" fill="{t["accent"]}" fill-opacity="0.12"/>')
    lines.append(f'<polyline points="{poly}" fill="none" stroke="{t["accent"]}" stroke-width="2.5" stroke-linejoin="round"/>')
    for px, py, lbl, val in pts:
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{t["accent"]}" stroke="{t["bg"]}" stroke-width="1.5"/>')
        lines.append(f'<text x="{px:.1f}" y="{py - 10:.1f}" text-anchor="middle" fill="{t["text"]}" font-family="ui-monospace,SFMono-Regular,monospace" font-size="11" font-weight="700">{val:.1f}</text>')
        lines.append(f'<text x="{px:.1f}" y="{y1 + 20}" text-anchor="middle" fill="{t["muted"]}" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif" font-size="11">{lbl}</text>')

    lines.append('</svg>')
    return "\n".join(lines)

for mode in ("dark", "light"):
    (ASSETS / f"benchmarks-{mode}.svg").write_text(make_bench_svg(mode))
    (ASSETS / f"progression-{mode}.svg").write_text(make_prog_svg(mode))
print("Generated 4 SVGs in", ASSETS)
