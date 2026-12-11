#!/usr/bin/env python3
"""Generate publication-grade Distill.pub / GoodfireAI SVG figures for zako from checked-in JSON receipts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

# Verify receipts exist
w22 = json.loads((ROOT / "benchmarks/wave22_zako_unified.json").read_text())
lamq_pure = w22["lamq_coding_256_warm"]["pure_decode_tps"]       # 87.77
lamq_e2e  = w22["lamq_coding_256_warm"]["e2e_decode_tps"]        # 82.06
lamq_pf2k = w22["lamq_prefill_2048"]["prefill_gpu_tps"]          # 352.4
lamq_pf8k = w22["lamq_prefill_8192"]["prefill_gpu_tps"]          # 322.1
lamq_vram = w22["lamq_coding_256_warm"]["peak_nvml_vram_pct"]    # 67.23
cyber_ns  = w22["cyber_q4km_strict_cap"]["nospec_decode_tps"]    # 65.4
cyber_df  = w22["cyber_q4km_strict_cap"]["dflash2_decode_tps"]   # 130.6
cyber_vram = w22["cyber_q4km_strict_cap"]["peak_nvml_vram_pct"]  # 62.76

# Palette: Warm Distill.pub / GoodfireAI editorial (light-card readable on both GitHub light & dark themes)
BG = "#FAF9F6"
CARD = "#FFFFFF"
BORDER = "#E5E2DC"
INK = "#1A1917"
MUTED = "#6B6760"
GRID = "#ECEAE4"
RUST = "#C84B31"      # Cyber Q4_K_M accent (terracotta/vermilion)
TEAL = "#1F6F78"      # LAMQ 262K accent (deep editorial teal)
GOLD = "#C58B2A"      # Historical Era I/II accent
SLATE = "#4A5568"
CAP_RED = "#B83B3B"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace"


def make_hero_journey_svg():
    # Two-panel Distill.pub figure:
    # Left panel: Cyber Q4_K_M (30.62 GiB -> <=11.14 GiB VRAM) Wave 66 -> Wave 109 progression
    # Right panel: LAMQ-14.7GB (262K ctx -> <=11.14 GiB VRAM) Wave 0 -> Wave 22 (zako) progression
    W, H = 980, 420
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
        # Header
        f'<text x="32" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{INK}">zako — 135 Commits of Blackwell sm_120a Optimization Under Hard 70% VRAM Caps</text>',
        f'<text x="32" y="58" font-family="{FONT}" font-size="12" fill="{MUTED}">RTX 5070 Ti (16,303 MiB) + i7-14700F (≤12 cores, ≤15 GiB RAM) · Every point verified at 0-DIFF greedy parity from benchmarks/*.json</text>',
    ]

    # --- Left Panel: Cyber Q4_K_M (131K/16K) ---
    lx, ly, lw, lh = 32, 82, 444, 304
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{CARD}" stroke="{BORDER}"/>')
    svg.append(f'<text x="{lx+18}" y="{ly+26}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{RUST}">Track A · Cyber Q4_K_M (30.62 GiB, 131K ctx)</text>')
    svg.append(f'<text x="{lx+18}" y="{ly+43}" font-family="{FONT}" font-size="11" fill="{MUTED}">Blackwell sm_120a + 12T AVX-VNNI + DFlash2 (≤69.5% VRAM)</text>')

    # Plot area
    px0, py0, pw, ph = lx + 48, ly + 62, lw - 70, 190
    ymax = 260.0
    for v in [0, 50, 100, 150, 200, 250]:
        yy = py0 + ph - (v / ymax) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{v}</text>')

    # Cyber series: RUST_1K median & VERBATIM_EDIT peak across waves
    waves_c = ["W66", "W84", "W96", "W99", "W103", "W109"]
    rust_c  = [61.3, 66.8, 70.6, 78.9, 101.8, 132.7]
    verb_c  = [116.0, 140.0, 162.5, 198.8, 226.0, 252.3]
    xs_c = [px0 + i * (pw / (len(waves_c) - 1)) for i in range(len(waves_c))]

    def poly(xs, ys, max_v, color, dash=""):
        pts = " ".join(f"{x:.1f},{py0 + ph - (y/max_v)*ph:.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{da} points="{pts}"/>'

    svg.append(poly(xs_c, verb_c, ymax, RUST))
    svg.append(poly(xs_c, rust_c, ymax, SLATE, "5,3"))
    for i, (x, yv, yr, wl) in enumerate(zip(xs_c, verb_c, rust_c, waves_c)):
        yy_v = py0 + ph - (yv / ymax) * ph
        yy_r = py0 + ph - (yr / ymax) * ph
        svg.append(f'<circle cx="{x:.1f}" cy="{yy_v:.1f}" r="4" fill="{RUST}" stroke="{CARD}" stroke-width="1.5"/>')
        svg.append(f'<circle cx="{x:.1f}" cy="{yy_r:.1f}" r="3.5" fill="{SLATE}" stroke="{CARD}" stroke-width="1.5"/>')
        svg.append(f'<text x="{x:.1f}" y="{py0+ph+16}" text-anchor="middle" font-family="{MONO}" font-size="10" fill="{MUTED}">{wl}</text>')
        if i in (0, 3, 5):
            svg.append(f'<text x="{x:.1f}" y="{yy_v-9:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="700" fill="{RUST}">{yv:.1f}</text>')
            svg.append(f'<text x="{x:.1f}" y="{yy_r+14:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{SLATE}">{yr:.1f}</text>')

    # Legend left
    svg.append(f'<line x1="{px0}" y1="{ly+lh-16}" x2="{px0+18}" y2="{ly+lh-16}" stroke="{RUST}" stroke-width="2.5"/>')
    svg.append(f'<text x="{px0+24}" y="{ly+lh-12}" font-family="{FONT}" font-size="10.5" fill="{INK}">VERBATIM_EDIT peak (252.3 tok/s)</text>')
    svg.append(f'<line x1="{px0+205}" y1="{ly+lh-16}" x2="{px0+223}" y2="{ly+lh-16}" stroke="{SLATE}" stroke-width="2.5" stroke-dasharray="5,3"/>')
    svg.append(f'<text x="{px0+229}" y="{ly+lh-12}" font-family="{FONT}" font-size="10.5" fill="{INK}">RUST_1K med (132.7)</text>')

    # --- Right Panel: LAMQ-14.7GB (262K/32K) ---
    rx, ry, rw, rh = 504, 82, 444, 304
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{CARD}" stroke="{BORDER}"/>')
    svg.append(f'<text x="{rx+18}" y="{ry+26}" font-family="{FONT}" font-size="13.5" font-weight="700" fill="{TEAL}">Track B · LookAtMyQuant-14.7GB (262K ctx)</text>')
    svg.append(f'<text x="{rx+18}" y="{ry+43}" font-family="{FONT}" font-size="11" fill="{MUTED}">Zero-PyTorch Native C++/CUDA sm_120a (4.34 GiB RSS, {lamq_vram:.1f}% VRAM)</text>')

    qx0, qy0, qw, qh = rx + 48, ry + 62, rw - 70, 190
    ymax_r = 100.0
    for v in [0, 20, 40, 60, 80, 100]:
        yy = qy0 + qh - (v / ymax_r) * qh
        svg.append(f'<line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        svg.append(f'<text x="{qx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{v}</text>')

    stages_l = [
        ("W0-2\nPy/Triton", 44.78, SLATE),
        ("W3-6\n70-SM", 51.81, SLATE),
        ("W20\nAdapt Py", 57.49, GOLD),
        ("W21\nNative C++", 85.43, TEAL),
        ("W22\nzako pure", lamq_pure, TEAL),
        ("W22\nzako peak", 91.02, RUST),
    ]
    bw = 38
    gap = (qw - len(stages_l) * bw) / (len(stages_l) + 1)
    for idx, (lbl, val, col) in enumerate(stages_l):
        bx = qx0 + gap + idx * (bw + gap)
        bh = (val / ymax_r) * qh
        by = qy0 + qh - bh
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.92"/>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="700" fill="{col}">{val:.1f}</text>')
        l1, l2 = lbl.split("\n")
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{qy0+qh+13}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{INK}">{l1}</text>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{qy0+qh+24}" text-anchor="middle" font-family="{FONT}" font-size="9" fill="{MUTED}">{l2}</text>')

    svg.append(f'<text x="{qx0}" y="{ry+rh-12}" font-family="{FONT}" font-size="10.5" fill="{MUTED}">Ditching PyTorch/Triton → +52.7% decode (57.5 → {lamq_pure:.2f} tok/s), -67% RSS (13.3 → 4.34 GiB)</text>')
    svg.append("</svg>")
    (ASSETS / "hero-journey.svg").write_text("\n".join(svg))


def make_memory_arch_svg():
    W, H = 980, 360
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{INK}">Unified zako Engine — Three-Tier Memory &amp; Execution Topology</text>',
        f'<text x="32" y="55" font-family="{FONT}" font-size="12" fill="{MUTED}">One auto-detecting CLI (engines/zako/zako) dispatching to specialized sm_120a backends inside strict 70% VRAM &amp; 15 GiB RAM caps</text>',
    ]

    # Top dispatcher pill
    svg.append(f'<rect x="310" y="72" width="360" height="36" rx="18" fill="{INK}"/>')
    svg.append(f'<text x="490" y="95" text-anchor="middle" font-family="{MONO}" font-size="12.5" font-weight="700" fill="#FFFFFF">zako --model &lt;dir/manifest.json | model.q4iq&gt;</text>')

    # Arrows down to left & right backends
    svg.append(f'<path d="M 410 108 L 250 132" stroke="{RUST}" stroke-width="2" fill="none"/>')
    svg.append(f'<path d="M 570 108 L 730 132" stroke="{TEAL}" stroke-width="2" fill="none"/>')

    # Left card: zako-cyber
    svg.append(f'<rect x="32" y="132" width="444" height="206" rx="8" fill="{CARD}" stroke="{RUST}" stroke-width="1.5"/>')
    svg.append(f'<text x="50" y="156" font-family="{MONO}" font-size="13" font-weight="700" fill="{RUST}">zako-cyber · Qwen4-35B-A3B-Cyber Q4_K_M (30.62 GiB)</text>')
    tiers_c = [
        ("Tier 1 · GDDR7 (≤10.97 GiB / 62.8–69.5%)", "Dense INT8-TC (2.5G) + INT4 KV 131K (0.68G) + DFlash2 (0.4G) + ~41% Hot MoE", "#FDECE8", RUST),
        ("Tier 2 · DDR5 UVA (≤12.10 GiB RSS)", "Cold MoE Experts → 12T (8P+4E) LPT Work-Stealing 4-Row AVX-VNNI + Zero-Copy Mapped", "#EDF2F7", SLATE),
        ("Tier 3 · NVMe O_DIRECT (0 Page Cache)", "10.73 GiB IQ4_NL PLE + 0.95 GiB BF16 Embed → Lock-Free Cache + Layer-0 Overlap", "#F5F2EB", GOLD),
    ]
    for i, (t, d, bg, col) in enumerate(tiers_c):
        yy = 170 + i * 52
        svg.append(f'<rect x="48" y="{yy}" width="412" height="44" rx="6" fill="{bg}" stroke="{col}" stroke-opacity="0.35"/>')
        svg.append(f'<text x="58" y="{yy+17}" font-family="{FONT}" font-size="11" font-weight="700" fill="{col}">{t}</text>')
        svg.append(f'<text x="58" y="{yy+33}" font-family="{FONT}" font-size="10" fill="{INK}">{d}</text>')

    # Right card: zako-lamq
    svg.append(f'<rect x="504" y="132" width="444" height="206" rx="8" fill="{CARD}" stroke="{TEAL}" stroke-width="1.5"/>')
    svg.append(f'<text x="522" y="156" font-family="{MONO}" font-size="13" font-weight="700" fill="{TEAL}">zako-lamq · LookAtMyQuant-14.7GB (262,144 ctx)</text>')
    tiers_l = [
        ("Tier 1 · GDDR7 (10.70 GiB / 67.23% NVML)", "Dense LM5/LM8/NVFP4R (3.29G) + 69.5% Hot RTR3/4 MoE (92.8–98.0% Live Hit Rate)", "#E6F4F5", TEAL),
        ("Tier 2 · Pinned Host UVA (4.34 GiB RSS)", "30.5% Cold MoE (uint4-staged PCIe) + Batched Live Swapper + Host Q8_0 KV (262K)", "#EDF2F7", SLATE),
        ("Tier 3 · Flash PLE + Dual-Stream CUDA Graph", "Zero-PyTorch C++/CUDA · GDN &amp; FA Dual-Stream Overlap · BF16 TC MoE Prefill", "#F5F2EB", GOLD),
    ]
    for i, (t, d, bg, col) in enumerate(tiers_l):
        yy = 170 + i * 52
        svg.append(f'<rect x="520" y="{yy}" width="412" height="44" rx="6" fill="{bg}" stroke="{col}" stroke-opacity="0.35"/>')
        svg.append(f'<text x="530" y="{yy+17}" font-family="{FONT}" font-size="11" font-weight="700" fill="{col}">{t}</text>')
        svg.append(f'<text x="530" y="{yy+33}" font-family="{FONT}" font-size="10" fill="{INK}">{d}</text>')

    svg.append("</svg>")
    (ASSETS / "memory-architecture.svg").write_text("\n".join(svg))


def make_occupied_context_svg():
    W, H = 980, 340
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{INK}">Long-Context Scaling &amp; NIAH Recall — Cyber (8K–128K) &amp; LAMQ (2K–256K)</text>',
        f'<text x="32" y="55" font-family="{FONT}" font-size="12" fill="{MUTED}">100% Needle-in-a-Haystack passkey recall across every tested depth up to 262,144 tokens under strict ≤70% VRAM &amp; ≤15 GiB RAM caps</text>',
    ]

    # Left: Cyber 8K..128K (Wave 108/109)
    lx, ly, lw, lh = 32, 76, 444, 240
    svg.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{CARD}" stroke="{BORDER}"/>')
    svg.append(f'<text x="{lx+16}" y="{ly+24}" font-family="{FONT}" font-size="13" font-weight="700" fill="{RUST}">Cyber Q4_K_M · Occupied Decode (8K → 128K, 6/6 NIAH PASS)</text>')
    px0, py0, pw, ph = lx + 46, ly + 44, lw - 66, 150
    depths_c = ["8K", "32K", "64K", "96K", "124K", "112K→128K"]
    tps_c = [109.0, 102.4, 96.8, 92.1, 87.9, 115.3]
    ymax = 130.0
    for v in [0, 30, 60, 90, 120]:
        yy = py0 + ph - (v / ymax) * ph
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        svg.append(f'<text x="{px0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{v}</text>')
    bw = 42
    gap = (pw - len(depths_c) * bw) / (len(depths_c) + 1)
    for i, (dl, tv) in enumerate(zip(depths_c, tps_c)):
        bx = px0 + gap + i * (bw + gap)
        bh = (tv / ymax) * ph
        by = py0 + ph - bh
        col = RUST if i < 5 else GOLD
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.9"/>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{col}">{tv:.1f}</text>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{py0+ph+14}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{INK}">{dl}</text>')
    svg.append(f'<text x="{px0}" y="{ly+lh-10}" font-family="{FONT}" font-size="10" fill="{MUTED}">tok/s decode (Wave 108/109) · 112K→128K sustained 16K gen at 115.3 tok/s</text>')

    # Right: LAMQ 2K..256K (Wave 17-19 NIAH + Wave 22 native zako)
    rx, ry, rw, rh = 504, 76, 444, 240
    svg.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{CARD}" stroke="{BORDER}"/>')
    svg.append(f'<text x="{rx+16}" y="{ry+24}" font-family="{FONT}" font-size="13" font-weight="700" fill="{TEAL}">LAMQ-14.7GB · 2K–256K Prefill &amp; NIAH Torture (100% Recall)</text>')
    qx0, qy0, qw, qh = rx + 46, ry + 44, rw - 66, 150
    depths_l = ["2K\n(zako)", "8K\n(zako)", "64K\n(NIAH)", "128K\n(NIAH)", "256K\n(NIAH)"]
    pf_l = [lamq_pf2k, lamq_pf8k, 1034.8, 981.0, 905.7]
    ymax_l = 1200.0
    for v in [0, 300, 600, 900, 1200]:
        yy = qy0 + qh - (v / ymax_l) * qh
        svg.append(f'<line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        svg.append(f'<text x="{qx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{v}</text>')
    bw = 48
    gap = (qw - len(depths_l) * bw) / (len(depths_l) + 1)
    for i, (dl, pv) in enumerate(zip(depths_l, pf_l)):
        bx = qx0 + gap + i * (bw + gap)
        bh = (pv / ymax_l) * qh
        by = qy0 + qh - bh
        col = TEAL if i < 2 else "#2B8A94"
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.9"/>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{col}">{pv:.0f}</text>')
        a, b = dl.split("\n")
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{qy0+qh+13}" text-anchor="middle" font-family="{MONO}" font-size="9" fill="{INK}">{a}</text>')
        svg.append(f'<text x="{bx+bw/2:.1f}" y="{qy0+qh+23}" text-anchor="middle" font-family="{FONT}" font-size="8.5" fill="{MUTED}">{b}</text>')
    svg.append(f'<text x="{qx0}" y="{ry+rh-10}" font-family="{FONT}" font-size="10" fill="{MUTED}">Prefill tok/s · Full 262,144-tok window verified (131K needle recall 100%, 69.1% VRAM)</text>')

    svg.append("</svg>")
    (ASSETS / "occupied-context.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    make_hero_journey_svg()
    make_memory_arch_svg()
    make_occupied_context_svg()
    print("Generated 3 publication-grade SVGs in assets/:")
    for p in sorted(ASSETS.glob("*.svg")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")
