#!/usr/bin/env python3
"""Render fabric-nest input + output JSON to an SVG (flips y-axis so (0,0) is bottom-left)."""

import argparse
import json
from pathlib import Path


PALETTE = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#9333ea", "#0891b2",
    "#e11d48", "#4f46e5", "#0d9488", "#ca8a04", "#7c3aed", "#ea580c",
]


def render_svg(prob: dict, sol: dict) -> str:
    length = float(prob["L"])
    width = float(prob["W"])
    radii = {p["id"]: float(p["radius"]) for p in prob["pieces"] if "radius" in p}

    placements = sol.get("placements", [])
    set_ids = sorted({pl["set_id"] for pl in placements})
    n_sets = len(set_ids)

    pad = 40.0
    vw = length + 2 * pad
    vh = width + 2 * pad

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw:.1f} {vh:.1f}" width="1600" height="440">',
        f'  <rect x="0" y="0" width="{vw:.1f}" height="{vh:.1f}" fill="#f8fafc"/>',
        f'  <text x="{pad:.1f}" y="25" font-family="monospace" font-size="18" fill="#0f172a">'
        f'Fabric {int(length)}x{int(width)} mm | sets n={n_sets} | placements={len(placements)} | origin (0,0) = bottom-left</text>',
        f'  <g transform="translate({pad:.1f},{pad:.1f})">',
        f'    <rect x="0" y="0" width="{length:.1f}" height="{width:.1f}" fill="#ffffff" stroke="#0f172a" stroke-width="3"/>',
    ]

    for pl in placements:
        sid = int(pl["set_id"])
        color = PALETTE[(sid - 1) % len(PALETTE)]
        pid = pl["piece_id"]
        if "vertices" in pl and pl["vertices"] is not None:
            pts_str = " ".join(f"{x:.4f},{(width - y):.4f}" for x, y in pl["vertices"])
            lines.append(
                f'    <polygon points="{pts_str}" fill="{color}" fill-opacity="0.35" '
                f'stroke="{color}" stroke-width="1.2"><title>set {sid}: {pid}</title></polygon>'
            )
        elif "center" in pl and pl["center"] is not None:
            cx, cy = pl["center"]
            r = radii.get(pid, 1.0)
            lines.append(
                f'    <circle cx="{cx:.4f}" cy="{(width - cy):.4f}" r="{r:.4f}" '
                f'fill="{color}" fill-opacity="0.35" stroke="{color}" stroke-width="1.2">'
                f'<title>set {sid}: {pid} (r={r:.0f})</title></circle>'
            )

    # Mark (0,0) at bottom-left
    lines.append(f'    <circle cx="0" cy="{width:.1f}" r="8" fill="#ef4444"/>')
    lines.append("  </g>")
    lines.append("</svg>\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Render input + output JSON to SVG")
    ap.add_argument("input_json", type=Path)
    ap.add_argument("output_json", type=Path)
    ap.add_argument("output_svg", type=Path)
    args = ap.parse_args()

    prob = json.loads(args.input_json.read_text(encoding="utf-8"))
    sol = json.loads(args.output_json.read_text(encoding="utf-8"))
    svg = render_svg(prob, sol)
    args.output_svg.parent.mkdir(parents=True, exist_ok=True)
    args.output_svg.write_text(svg, encoding="utf-8")
    print(f"Wrote SVG to {args.output_svg}")


if __name__ == "__main__":
    main()
