"""Generate clean, solid-pastel Excalidraw architecture diagram (.svg + .excalidraw) for ApparelEval v2."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
WEB_DIR = REPO_ROOT / "web"

BOXES: list[dict[str, Any]] = [
    {"id": "hf", "x": 36, "y": 115, "w": 232, "h": 98, "fill": "#FDECE6", "stroke": "#D94E1F",
     "title": "HF Fashion Corpus", "sub": "44,072 real apparel SKUs\nRetina 480×640 HD studio photos\nDuckDB 32.5 ms Parquet rollup"},
    {"id": "seg", "x": 36, "y": 255, "w": 232, "h": 100, "fill": "#DBEAFE", "stroke": "#1D4ED8",
     "title": "Foreground + Torso Mask", "sub": "Stability Remove-Background\nIntersected w/ torso ROI box\nFreezes face & lower-body pixels"},

    {"id": "diff", "x": 340, "y": 115, "w": 264, "h": 116, "fill": "#FEF3C7", "stroke": "#D97706",
     "title": "Bedrock Stability Diffusion", "sub": "1. Search-Replace (unconstrained)\n2. Search-Recolor (semantic dye)\n3. Mask-Locked Torso Inpaint\nLive us-west-2 inference profiles"},
    {"id": "comp", "x": 340, "y": 262, "w": 264, "h": 95, "fill": "#D1FAE5", "stroke": "#059669",
     "title": "Pixel-Locked Compositor", "sub": "Feathered alpha garment blend\nGuarantees Face SSIM = 1.000\nEliminates lower-garment bleed"},

    {"id": "siglip", "x": 676, "y": 115, "w": 266, "h": 116, "fill": "#DBEAFE", "stroke": "#1D4ED8",
     "title": "Google SigLIP CV Engine", "sub": "google/siglip-base-patch16-224\n768-dim image & text vectors\nSigLIP-I identity + SigLIP-T align\nVisual Image & Text Search"},
    {"id": "ssim", "x": 676, "y": 262, "w": 266, "h": 95, "fill": "#FEE2E2", "stroke": "#DC2626",
     "title": "Region SSIM & Bleed Gate", "sub": "Face-Region SSIM (drift guard)\nNon-Target SSIM (bleed guard)\nPSNR + wall-clock latency (ms)"},

    {"id": "nova", "x": 1012, "y": 115, "w": 250, "h": 112, "fill": "#F3E8FF", "stroke": "#6D28D9",
     "title": "Bedrock Nova Vision Judge", "sub": "us.amazon.nova-lite-v1:0\nReads BOTH real JPEGs directly\nFlags identity drift & dye bleed"},
    {"id": "aws", "x": 1012, "y": 262, "w": 250, "h": 95, "fill": "#FAF7F2", "stroke": "#18181B",
     "title": "CloudFront + S3 + Lambda", "sub": "Private S3 OAC + Lambda URL\n60s timeout for live diffusion\nServerless zero-idle hosting"},
]

ARROWS = [
    ("hf", "diff", "HD JPEGs"),
    ("seg", "diff", "torso mask"),
    ("seg", "comp", "alpha lock"),
    ("diff", "comp", "raw sample"),
    ("comp", "siglip", "768-d embed"),
    ("comp", "ssim", "face/hem crop"),
    ("siglip", "nova", "CV metrics"),
    ("ssim", "nova", "flags"),
    ("nova", "aws", "JSON + JPEG"),
]


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    by_id = {b["id"]: b for b in BOXES}
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1300 440" width="1300" height="440">',
        "  <defs>",
        '    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '      <path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="#18181B" stroke-width="2" stroke-linecap="round"/>',
        "    </marker>",
        "  </defs>",
        '  <rect x="0" y="0" width="1300" height="440" rx="12" fill="#FAF7F2"/>',
        '  <text x="36" y="42" font-family="Schibsted Grotesk, system-ui, sans-serif" font-size="21" font-weight="800" fill="#141413">ApparelEval — Real Generative Media AI, Mask-Locked Diffusion &amp; Google SigLIP Pipeline</text>',
        '  <text x="36" y="65" font-family="Inter, system-ui, sans-serif" font-size="13" fill="#52514E">Live AWS Bedrock Stability Diffusion (us-west-2) + Google SigLIP 768-dim Multimodal Search + Amazon Bedrock Nova Lite Vision Judge</text>',
    ]
    lanes = [
        (36, "1. HD DATA & MASKING"),
        (340, "2. LIVE BEDROCK DIFFUSION"),
        (676, "3. GOOGLE SIGLIP & SSIM EVAL"),
        (1012, "4. VISION JUDGE & AWS"),
    ]
    for lx, title in lanes:
        lines.append(f'  <text x="{lx}" y="98" font-family="Martian Mono, monospace" font-size="10.5" font-weight="700" fill="#52514E">{_esc(title)}</text>')

    for src, dst, lbl in ARROWS:
        sb, db = by_id[src], by_id[dst]
        x1, y1 = sb["x"] + sb["w"], sb["y"] + sb["h"] / 2.0
        x2, y2 = db["x"], db["y"] + db["h"] / 2.0
        if src == "diff" and dst == "comp":
            x1, y1 = sb["x"] + sb["w"] / 2.0, sb["y"] + sb["h"]
            x2, y2 = db["x"] + db["w"] / 2.0, db["y"] - 2
            lines.append(f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#18181B" stroke-width="2" marker-end="url(#arr)"/>')
            continue
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 7.0
        d = f"M {x1:.1f} {y1:.1f} C {mx:.1f} {y1:.1f}, {mx:.1f} {y2:.1f}, {x2 - 4:.1f} {y2:.1f}"
        lines.append(f'  <path d="{d}" fill="none" stroke="#18181B" stroke-width="1.9" stroke-dasharray="6 4" marker-end="url(#arr)"/>')
        lines.append(f'  <rect x="{mx - 38:.1f}" y="{my - 10:.1f}" width="76" height="17" rx="4" fill="#FFFFFF" stroke="#18181B" stroke-width="1.2"/>')
        lines.append(f'  <text x="{mx:.1f}" y="{my + 2:.1f}" text-anchor="middle" font-family="Martian Mono, monospace" font-size="9.5" font-weight="700" fill="#141413">{_esc(lbl)}</text>')

    for b in BOXES:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        # Offset hard shadow matching AegisOps style
        lines.append(f'  <rect x="{x + 4}" y="{y + 4}" width="{w}" height="{h}" rx="8" fill="#18181B"/>')
        lines.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{b["fill"]}" stroke="{b["stroke"]}" stroke-width="2.2"/>')
        lines.append(f'  <text x="{x + 14}" y="{y + 26}" font-family="Schibsted Grotesk, system-ui, sans-serif" font-size="14.5" font-weight="800" fill="#141413">{_esc(b["title"])}</text>')
        for i, line in enumerate(b["sub"].split("\n")):
            lines.append(f'  <text x="{x + 14}" y="{y + 46 + i * 16}" font-family="Inter, system-ui, sans-serif" font-size="11.2" fill="#27272A">{_esc(line)}</text>')

    lines.append('  <rect x="36" y="388" width="1226" height="32" rx="6" fill="#18181B"/>')
    lines.append('  <text x="54" y="409" font-family="Martian Mono, monospace" font-size="11" fill="#F4F4F5">Verified Real Pipeline: 44,072 HF SKUs | Live AWS Bedrock Stability Diffusion | Google SigLIP 768-dim | Mask-Locked Face SSIM = 1.000</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_excalidraw() -> dict[str, Any]:
    els = []
    for i, b in enumerate(BOXES):
        els.append({
            "id": b["id"], "type": "rectangle", "x": b["x"], "y": b["y"], "width": b["w"], "height": b["h"],
            "strokeColor": b["stroke"], "backgroundColor": b["fill"], "fillStyle": "solid",
            "strokeWidth": 2, "roughness": 1, "roundness": {"type": 3}, "seed": 2000 + i,
        })
        els.append({
            "id": f"{b['id']}_t", "type": "text", "x": b["x"] + 12, "y": b["y"] + 12,
            "width": b["w"] - 24, "height": b["h"] - 20, "text": f"{b['title']}\n{b['sub']}",
            "fontSize": 14, "fontFamily": 1, "strokeColor": "#141413",
        })
    return {"type": "excalidraw", "version": 2, "source": "appareleval-genmedia", "elements": els, "appState": {"viewBackgroundColor": "#FAF7F2"}}


def main() -> None:
    svg = build_svg()
    ET.fromstring(svg)
    ex = json.dumps(build_excalidraw(), indent=2)
    for d in (DOCS_DIR, WEB_DIR):
        d.mkdir(parents=True, exist_ok=True)
        (d / "architecture.svg").write_text(svg, encoding="utf-8")
        (d / "architecture.excalidraw").write_text(ex, encoding="utf-8")
    print("Generated and XML-validated ApparelEval v2 architecture board.")


if __name__ == "__main__":
    main()
