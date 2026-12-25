#!/usr/bin/env python3
"""Generate clean, light-themed publication-ready charts from measured Phase 1 & Phase 2 JSON results.

Produces crisp vector SVGs and high-DPI PNGs under docs/assets/ using pure Python + Chromium
(zero external matplotlib/seaborn dependencies required on edge hardware).
"""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import subprocess
from typing import Any


# Publication light-theme palette (colorblind-friendly, crisp print/screen contrast)
BG = "#FFFFFF"
PLOT_BG = "#F8FAFC"
GRID = "#E2E8F0"
AXIS = "#334155"
INK = "#0F172A"
MUTED = "#475569"

C_BLUE = "#2563EB"
C_EMERALD = "#059669"
C_AMBER = "#D97706"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"


def _svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <defs>\n'
        f'    <style>\n'
        f'      text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}\n'
        f'      .title {{ font-size: 18px; font-weight: 700; fill: {INK}; }}\n'
        f'      .subtitle {{ font-size: 12.5px; fill: {MUTED}; }}\n'
        f'      .axis-label {{ font-size: 13px; font-weight: 600; fill: {AXIS}; }}\n'
        f'      .tick {{ font-size: 11.5px; fill: {MUTED}; }}\n'
        f'      .anno {{ font-size: 11.5px; font-weight: 600; fill: {INK}; }}\n'
        f'      .legend {{ font-size: 12px; fill: {INK}; }}\n'
        f'    </style>\n'
        f'  </defs>\n'
        f'  <rect width="{w}" height="{h}" fill="{BG}" rx="6"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def build_recall_vs_fps_svg(p1: dict[str, Any]) -> str:
    """Chart 1: Detection Recall (IoU >= 0.50) vs Real On-Board Processing FPS (A, B, C, D, E)."""
    w, h = 860, 500
    ml, mr, mt, mb = 84, 42, 74, 72
    pw, ph = w - ml - mr, h - mt - mb

    modes_meta = [
        ("A_always_500m", "A: Always 500M", C_SLATE, "circle"),
        ("E_published_standard", "E: Published Standard", C_PURPLE, "square"),
        ("C_conf_only", "C: Conf-Only Retry", C_AMBER, "triangle"),
        ("D_conf_plus_landmark", "D: Conf + Landmark Retry", C_BLUE, "diamond"),
        ("B_always_25g", "B: Always 2.5G", C_EMERALD, "circle"),
    ]
    res = p1["held_out_results"]
    pts = []
    for key, label, color, shape in modes_meta:
        r = res[key]
        fps = float(r["onboard_timing"]["e2e_fps"])
        rec = float(r["det_recall_iou50"]) * 100.0
        id_rate = float(r["correct_id_rate"]) * 100.0
        retry = float(r["retry_rate_pct"])
        pts.append((key, label, color, shape, fps, rec, id_rate, retry))

    xs = [p[4] for p in pts]
    ys = [p[5] for p in pts]
    xmin = max(0.0, min(xs) - 2.0)
    xmax = max(xs) + 2.0
    ymin = max(0.0, min(ys) - 4.0)
    ymax = min(100.0, max(ys) + 4.0)

    def sx(v: float) -> float:
        return ml + (v - xmin) / max(1e-6, xmax - xmin) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - ymin) / max(1e-6, ymax - ymin) * ph

    parts = [
        f'  <text x="{ml}" y="30" class="title">Detection Recall vs. On-Board Processing Speed (Orange Pi 5 Pro CPU)</text>',
        f'  <text x="{ml}" y="50" class="subtitle">Held-out split ({p1["metadata"]["eval_frames"]} frames, 9 clips, 6T det / 4T emb FP32) · Upper-right is better</text>',
        f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{PLOT_BG}" stroke="{GRID}" stroke-width="1"/>',
    ]

    # Grid & ticks
    for i in range(6):
        yv = ymin + (ymax - ymin) * i / 5.0
        yy = sy(yv)
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}%</text>')
    for i in range(6):
        xv = xmin + (xmax - xmin) * i / 5.0
        xx = sx(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    # Axes
    parts.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <text x="{ml + pw/2:.1f}" y="{h - 22}" text-anchor="middle" class="axis-label">End-to-End Processing Speed (FPS, uncached Orange Pi CPU)</text>')
    parts.append(f'  <text x="24" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 24 {mt + ph/2:.1f})" class="axis-label">Detection Recall @ IoU ≥ 0.50 (%)</text>')

    # Connecting dashed guide from A -> E -> C/D -> B sorted by FPS descending
    sorted_pts = sorted(pts, key=lambda p: p[4], reverse=True)
    poly = " ".join(f"{sx(p[4]):.1f},{sy(p[5]):.1f}" for p in sorted_pts)
    parts.append(f'  <polyline points="{poly}" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-dasharray="5,5"/>')

    # Smart non-overlapping label offsets
    offsets = {
        "A_always_500m": (-8, -26, "end"),
        "E_published_standard": (-8, 22, "end"),
        "C_conf_only": (12, 20, "start"),
        "D_conf_plus_landmark": (0, -28, "middle"),
        "B_always_25g": (14, 4, "start"),
    }
    for key, label, color, _shape, fps, rec, id_rate, retry in pts:
        cx, cy = sx(fps), sy(rec)
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{color}" stroke="#FFFFFF" stroke-width="2"/>')
        dx, dy, anchor = offsets.get(key, (10, -10, "start"))
        tx, ty = cx + dx, cy + dy
        # Clamp inside right edge
        if anchor == "start" and tx > ml + pw - 140:
            anchor = "end"
            tx = cx - 12
        parts.append(f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" class="anno" fill="{color}">{escape(label)}</text>')
        parts.append(f'  <text x="{tx:.1f}" y="{ty+14:.1f}" text-anchor="{anchor}" class="tick">{rec:.1f}% rec · {fps:.1f} FPS · {retry:.1f}% retry</text>')

    return _svg_wrap(w, h, "\n".join(parts))


def build_accuracy_vs_budget_svg(p1: dict[str, Any]) -> str:
    """Chart 2: Detection Recall & Identification Accuracy vs Executed Secondary-Detector Retry Budget."""
    w, h = 860, 500
    ml, mr, mt, mb = 84, 42, 76, 74
    pw, ph = w - ml - mr, h - mt - mb

    curve = p1["budget_curve"]
    c_pts = [(b["C_conf_only"]["retry_rate_pct"], b["C_conf_only"]["det_recall_iou50"] * 100.0, b["C_conf_only"]["correct_id_rate"] * 100.0) for b in curve]
    d_pts = [(b["D_conf_plus_landmark"]["retry_rate_pct"], b["D_conf_plus_landmark"]["det_recall_iou50"] * 100.0, b["D_conf_plus_landmark"]["correct_id_rate"] * 100.0) for b in curve]

    a_rec = p1["held_out_results"]["A_always_500m"]["det_recall_iou50"] * 100.0
    b_rec = p1["held_out_results"]["B_always_25g"]["det_recall_iou50"] * 100.0
    a_id = p1["held_out_results"]["A_always_500m"]["correct_id_rate"] * 100.0
    b_id = p1["held_out_results"]["B_always_25g"]["correct_id_rate"] * 100.0

    all_x = [p[0] for p in c_pts + d_pts]
    all_y = [p[1] for p in c_pts + d_pts] + [p[2] for p in c_pts + d_pts] + [a_rec, b_rec, a_id, b_id]
    xmin, xmax = 0.0, max(32.0, max(all_x) + 3.0)
    ymin = max(0.0, min(all_y) - 5.0)
    ymax = min(100.0, max(all_y) + 5.0)

    def sx(v: float) -> float:
        return ml + (v - xmin) / max(1e-6, xmax - xmin) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - ymin) / max(1e-6, ymax - ymin) * ph

    parts = [
        f'  <text x="{ml}" y="30" class="title">Detection Recall &amp; Correct ID Rate vs. Executed 2.5G Retry Budget</text>',
        f'  <text x="{ml}" y="50" class="subtitle">Thresholds frozen per budget on tuning split; evaluated on identity-disjoint held-out split</text>',
        f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{PLOT_BG}" stroke="{GRID}" stroke-width="1"/>',
    ]

    for i in range(6):
        yv = ymin + (ymax - ymin) * i / 5.0
        yy = sy(yv)
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}%</text>')
    for xv in range(0, int(xmax) + 1, 5):
        xx = sx(float(xv))
        parts.append(f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{xv}%</text>')

    # Horizontal reference lines for Always 500M and Always 2.5G detection recall
    parts.append(f'  <line x1="{ml}" y1="{sy(b_rec):.1f}" x2="{ml+pw}" y2="{sy(b_rec):.1f}" stroke="{C_EMERALD}" stroke-width="1.3" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{ml+pw-6}" y="{sy(b_rec)-6:.1f}" text-anchor="end" class="tick" fill="{C_EMERALD}">Always 2.5G Recall ({b_rec:.1f}%)</text>')
    parts.append(f'  <line x1="{ml}" y1="{sy(a_rec):.1f}" x2="{ml+pw}" y2="{sy(a_rec):.1f}" stroke="{C_SLATE}" stroke-width="1.3" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{ml+pw-6}" y="{sy(a_rec)+14:.1f}" text-anchor="end" class="tick" fill="{C_SLATE}">Always 500M Recall ({a_rec:.1f}%)</text>')

    # Plot C & D Recall (solid) and Correct ID Rate (dashed)
    def plot_line(pts_xy: list[tuple[float, float]], color: str, dash: str = "") -> None:
        pts_sorted = sorted(pts_xy, key=lambda t: t[0])
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts_sorted)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.4"{d_attr}/>')
        for x, y in pts_sorted:
            parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>')

    plot_line([(x, r) for x, r, _ in c_pts], C_AMBER)
    plot_line([(x, r) for x, r, _ in d_pts], C_BLUE)
    plot_line([(x, i) for x, _, i in c_pts], C_AMBER, dash="4,4")
    plot_line([(x, i) for x, _, i in d_pts], C_BLUE, dash="4,4")

    parts.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <text x="{ml + pw/2:.1f}" y="{h - 22}" text-anchor="middle" class="axis-label">Executed Secondary-Detector (SCRFD-2.5G) Retry Rate (%)</text>')
    parts.append(f'  <text x="24" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 24 {mt + ph/2:.1f})" class="axis-label">Accuracy / Recall (%)</text>')

    # Clean legend box at bottom-right inside plot
    lx, ly = ml + pw - 275, mt + ph - 98
    parts.append(f'  <rect x="{lx}" y="{ly}" width="265" height="88" rx="6" fill="#FFFFFF" fill-opacity="0.94" stroke="{GRID}"/>')
    leg_rows = [
        (C_BLUE, "", "D: Conf + Landmark (Det Recall)"),
        (C_AMBER, "", "C: Conf-Only (Det Recall)"),
        (C_BLUE, "4,4", "D: Conf + Landmark (Correct ID)"),
        (C_AMBER, "4,4", "C: Conf-Only (Correct ID)"),
    ]
    for idx, (col, dsh, txt) in enumerate(leg_rows):
        ry = ly + 18 + idx * 19
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(f'  <line x1="{lx+12}" y1="{ry}" x2="{lx+36}" y2="{ry}" stroke="{col}" stroke-width="2.4"{da}/>')
        parts.append(f'  <text x="{lx+44}" y="{ry+4}" class="tick" fill="{INK}">{escape(txt)}</text>')

    return _svg_wrap(w, h, "\n".join(parts))


def build_category_breakdown_svg(p1: dict[str, Any]) -> str:
    """Chart 3: Detection Recall across difficulty categories (A, E, C, D, B)."""
    w, h = 920, 500
    ml, mr, mt, mb = 78, 30, 86, 82
    pw, ph = w - ml - mr, h - mt - mb

    res = p1["held_out_results"]
    cat_order = [
        ("normal", "Normal"),
        ("dim", "Dim Light"),
        ("distant_small", "Distant / Small"),
        ("head_rotation", "Head Rotation"),
        ("occlusion", "Occlusion"),
        ("multi_face", "Multi-Face"),
    ]
    cats = [(k, lbl) for k, lbl in cat_order if k in res["A_always_500m"]["by_category"] and res["A_always_500m"]["by_category"][k]["det_recall"] is not None]
    series = [
        ("A_always_500m", "A: 500M", C_SLATE),
        ("E_published_standard", "E: Std", C_PURPLE),
        ("C_conf_only", "C: Conf", C_AMBER),
        ("D_conf_plus_landmark", "D: Conf+LM", C_BLUE),
        ("B_always_25g", "B: 2.5G", C_EMERALD),
    ]

    ymin_cat, ymax_cat = 80.0, 100.0

    def sy(v: float) -> float:
        vc = max(ymin_cat, min(ymax_cat, v))
        return mt + ph - ((vc - ymin_cat) / (ymax_cat - ymin_cat)) * ph

    parts = [
        f'  <text x="{ml}" y="30" class="title">Detection Recall by Difficulty Category (Held-Out Evaluation Split)</text>',
        f'  <text x="{ml}" y="50" class="subtitle">IoU ≥ 0.50 recall across 6 non-empty categories (y-axis zoomed 80%–100%) · Empty scenes verified at 0.000 FPPI</text>',
        f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{PLOT_BG}" stroke="{GRID}" stroke-width="1"/>',
    ]

    # Top horizontal legend
    lx = ml
    for _, lbl, col in series:
        parts.append(f'  <rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx+18}" y="72" class="legend">{escape(lbl)}</text>')
        lx += 118

    for yv in [80, 84, 88, 92, 96, 100]:
        yy = sy(float(yv))
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    group_w = pw / max(1, len(cats))
    bar_w = min(22.0, (group_w * 0.78) / len(series))
    for gi, (ckey, clbl) in enumerate(cats):
        gx = ml + gi * group_w + (group_w - bar_w * len(series)) / 2.0
        for si, (mkey, _mlbl, col) in enumerate(series):
            val = float(res[mkey]["by_category"][ckey]["det_recall"]) * 100.0
            bx = gx + si * bar_w
            by = sy(val)
            bh = mt + ph - by
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-2:.1f}" height="{max(1.0, bh):.1f}" rx="2" fill="{col}"/>')
        cx = ml + (gi + 0.5) * group_w
        parts.append(f'  <text x="{cx:.1f}" y="{mt+ph+22}" text-anchor="middle" class="axis-label">{escape(clbl)}</text>')
        n_gt = res["A_always_500m"]["by_category"][ckey]["gt_faces"]
        parts.append(f'  <text x="{cx:.1f}" y="{mt+ph+38}" text-anchor="middle" class="tick">({n_gt} GT faces)</text>')

    parts.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <text x="22" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {mt + ph/2:.1f})" class="axis-label">Detection Recall @ IoU ≥ 0.50 (%)</text>')

    return _svg_wrap(w, h, "\n".join(parts))


def build_enrollment_ablation_svg(p2: dict[str, Any]) -> str:
    """Chart 4: Phase 2 Enrollment Ablation (A: Single vs B: Ordinary K=3 vs C: Quality+Diverse K=3)."""
    w, h = 820, 480
    ml, mr, mt, mb = 84, 36, 108, 72
    pw, ph = w - ml - mr, h - mt - mb

    st = p2["strategies"]
    groups = [
        ("A_single_image", "A: Single Image (K=1)"),
        ("B_ordinary_multi_3", "B: Ordinary Multi (K=3)"),
        ("C_quality_diverse_3", "C: Quality + Diverse (K=3)"),
    ]
    metrics = [
        ("correct_id_rate", "Correct ID Rate (%)", C_BLUE),
        ("unenrolled_rejection_rate", "Unenrolled Rejection (%)", C_EMERALD),
        ("enrolled_unknown_rate", "Enrolled Unknown Rate (%)", C_AMBER),
    ]

    def sy(v: float) -> float:
        return mt + ph - (v / 100.0) * ph

    meta = p2["metadata"]
    parts = [
        f'  <text x="{ml}" y="30" class="title">Quality- &amp; Diversity-Aware Enrollment Ablation (Fixed Cosine ≥ 0.45)</text>',
        f'  <text x="{ml}" y="50" class="subtitle">{meta["enrolled_identities"]} enrolled + {meta["unenrolled_identities"]} unenrolled identities · Identical candidate pools · Overhead {meta["assess_overhead_median_ms"]:.2f} ms/sample</text>',
        f'  <rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{PLOT_BG}" stroke="{GRID}" stroke-width="1"/>',
    ]

    lx = ml
    for _, mlbl, col in metrics:
        parts.append(f'  <rect x="{lx}" y="60" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx+18}" y="70" class="legend">{escape(mlbl)}</text>')
        lx += 220

    for yv in [0, 20, 40, 60, 80, 100]:
        yy = sy(float(yv))
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    group_w = pw / len(groups)
    bar_w = 46.0
    for gi, (gkey, glbl) in enumerate(groups):
        gx = ml + gi * group_w + (group_w - bar_w * len(metrics)) / 2.0
        for mi, (mkey, _mlbl, col) in enumerate(metrics):
            val = float(st[gkey][mkey]) * 100.0
            bx = gx + mi * bar_w
            by = sy(val)
            bh = mt + ph - by
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w-6:.1f}" height="{max(1.0, bh):.1f}" rx="3" fill="{col}"/>')
            parts.append(f'  <text x="{bx + (bar_w-6)/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="anno">{val:.1f}%</text>')
        cx = ml + (gi + 0.5) * group_w
        parts.append(f'  <text x="{cx:.1f}" y="{mt+ph+24}" text-anchor="middle" class="axis-label">{escape(glbl)}</text>')
        f_cnt = st[gkey]["total_false_ids"]
        f_den = st[gkey]["false_id_denominator"]
        parts.append(f'  <text x="{cx:.1f}" y="{mt+ph+42}" text-anchor="middle" class="tick">False IDs: {f_cnt} / {f_den}</text>')

    parts.append(f'  <line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="{AXIS}" stroke-width="1.5"/>')
    parts.append(f'  <text x="24" y="{mt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 24 {mt + ph/2:.1f})" class="axis-label">Rate (%)</text>')

    return _svg_wrap(w, h, "\n".join(parts))


def render_svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    """Render SVG to razor-sharp 2x PNG using headless Chromium."""
    subprocess.run(
        [
            "/usr/bin/chromium",
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            f"file://{svg_path.resolve()}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render light-themed publication charts from measured JSON results.")
    parser.add_argument(
        "--phase1-json",
        type=Path,
        default=Path("/home/hal/.gemini/antigravity-cli/brain/a509afd8-aa8e-4dba-97f9-1463c3051216/scratch/research_phase1/adaptive_selection_results.json"),
    )
    parser.add_argument(
        "--phase2-json",
        type=Path,
        default=Path("/home/hal/.gemini/antigravity-cli/brain/a509afd8-aa8e-4dba-97f9-1463c3051216/scratch/research_phase2/enrollment_quality_results.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs/assets")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_svg_dir = args.phase1_json.parent / "svg_tmp"
    tmp_svg_dir.mkdir(parents=True, exist_ok=True)

    p1 = json.loads(args.phase1_json.read_text(encoding="utf-8"))
    charts: list[tuple[str, str, int, int]] = [
        ("chart_recall_vs_fps", build_recall_vs_fps_svg(p1), 860, 500),
        ("chart_accuracy_vs_budget", build_accuracy_vs_budget_svg(p1), 860, 500),
        ("chart_category_breakdown", build_category_breakdown_svg(p1), 920, 500),
    ]
    if args.phase2_json.is_file():
        p2 = json.loads(args.phase2_json.read_text(encoding="utf-8"))
        charts.append(("chart_enrollment_ablation", build_enrollment_ablation_svg(p2), 820, 480))

    for stem, svg_text, w, h in charts:
        svg_path = tmp_svg_dir / f"{stem}.svg"
        png_path = args.out_dir / f"{stem}.png"
        svg_path.write_text(svg_text, encoding="utf-8")
        render_svg_to_png(svg_path, png_path, w, h)
        print(f"Rendered {png_path} ({w*2}x{h*2}px)")


if __name__ == "__main__":
    main()
