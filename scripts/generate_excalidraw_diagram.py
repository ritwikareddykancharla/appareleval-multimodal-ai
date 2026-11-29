#!/usr/bin/env python3
"""Generate an authentic hand-drawn Excalidraw (.excalidraw + .svg) architecture board for ApparelEval."""

from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


class CleanExcalidrawBoard:
    def __init__(self, width: int = 1600, height: int = 860, seed: int = 301) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.svg: List[str] = []
        self.elements: List[Dict[str, Any]] = []
        self._seq = 1

    def _nid(self) -> str:
        self._seq += 1
        return f"ex_{self._seq}"

    def _j(self, a: float = 1.0) -> float:
        return (self.rng.random() - 0.5) * 2.0 * a

    def _sketch_seg(self, x1: float, y1: float, x2: float, y2: float, rough: float = 0.95) -> str:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        amp = min(1.5, max(0.35, dist * 0.003 * rough))
        out = []
        for p in range(2):
            s = 1.0 if p == 0 else 0.55
            c1x = x1 + dx * 0.34 + self._j(amp * 1.3 * s)
            c1y = y1 + dy * 0.34 + self._j(amp * 1.3 * s)
            c2x = x1 + dx * 0.67 + self._j(amp * 1.3 * s)
            c2y = y1 + dy * 0.67 + self._j(amp * 1.3 * s)
            out.append(
                f"M {x1 + self._j(amp*s):.1f} {y1 + self._j(amp*s):.1f} "
                f"C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {x2 + self._j(amp*s):.1f} {y2 + self._j(amp*s):.1f}"
            )
        return " ".join(out)

    def zone(self, x: float, y: float, w: float, h: float, label: str, stroke: str, bg: str) -> None:
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{bg}" fill-opacity="0.48" '
            f'stroke="{stroke}" stroke-width="1.6" stroke-dasharray="8 6"/>'
        )
        self.svg.append(
            f'<text x="{x + 18}" y="{y + 28}" fill="{stroke}" '
            f'font-family="Caveat, Segoe Print, Chalkboard SE, sans-serif" font-size="18.5" font-weight="700">{esc(label)}</text>'
        )
        self.elements.append({
            "id": self._nid(), "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": bg, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "dashed", "roughness": 1, "opacity": 60,
            "roundness": {"type": 3}, "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        title: str,
        sub1: str = "",
        sub2: str = "",
        pill: str = "",
        stroke: str = "#1e1e1e",
    ) -> None:
        self.svg.append(f'<rect x="{x+3}" y="{y+4}" width="{w}" height="{h}" rx="10" fill="#0f172a" fill-opacity="0.045"/>')
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}"/>')

        r = 9.0
        d = " ".join([
            self._sketch_seg(x + r, y, x + w - r, y),
            self._sketch_seg(x + w, y + r, x + w, y + h - r),
            self._sketch_seg(x + w - r, y + h, x + r, y + h),
            self._sketch_seg(x, y + h - r, x, y + r),
            f"M {x:.1f} {y+r:.1f} Q {x:.1f} {y:.1f} {x+r:.1f} {y:.1f}",
            f"M {x+w-r:.1f} {y:.1f} Q {x+w:.1f} {y:.1f} {x+w:.1f} {y+r:.1f}",
            f"M {x+w:.1f} {y+h-r:.1f} Q {x+w:.1f} {y+h:.1f} {x+w-r:.1f} {y+h:.1f}",
            f"M {x+r:.1f} {y+h:.1f} Q {x:.1f} {y+h:.1f} {x:.1f} {y+h-r:.1f}",
        ])
        self.svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')

        cx = x + w / 2.0
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 32:.1f}" text-anchor="middle" fill="#18181b" '
            f'font-family="Schibsted Grotesk, Inter, -apple-system, sans-serif" font-size="14.8" font-weight="700">{esc(title)}</text>'
        )
        if sub1:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 53:.1f}" text-anchor="middle" fill="#3f3f46" '
                f'font-family="Geist Mono, JetBrains Mono, Menlo, monospace" font-size="11.2">{esc(sub1)}</text>'
            )
        if sub2:
            self.svg.append(
                f'<text x="{cx:.1f}" y="{y + 72:.1f}" text-anchor="middle" fill="#52525b" '
                f'font-family="Geist Mono, JetBrains Mono, Menlo, monospace" font-size="11.2">{esc(sub2)}</text>'
            )
        if pill:
            pw = max(92.0, len(pill) * 6.6 + 20.0)
            px = cx - pw / 2.0
            py = y + h - 30.0
            self.svg.append(
                f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="21" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.svg.append(
                f'<text x="{cx:.1f}" y="{py + 14.5:.1f}" text-anchor="middle" fill="#18181b" '
                f'font-family="Geist Mono, JetBrains Mono, Menlo, monospace" font-size="10.4" font-weight="600">{esc(pill)}</text>'
            )

        self.elements.append({
            "id": self._nid(), "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
            "roundness": {"type": 3}, "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def cylinder(self, x: float, y: float, w: float, h: float, fill: str, title: str, sub1: str, sub2: str, stroke: str = "#1e1e1e") -> None:
        ry = 13.0
        cx = x + w / 2.0
        self.svg.append(
            f'<path d="M {x} {y+ry} L {x} {y+h-ry} A {w/2} {ry} 0 0 0 {x+w} {y+h-ry} L {x+w} {y+ry} Z" fill="{fill}"/>'
        )
        self.svg.append(f'<ellipse cx="{cx}" cy="{y+ry}" rx="{w/2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="1.85"/>')
        sides = f"{self._sketch_seg(x, y+ry, x, y+h-ry)} {self._sketch_seg(x+w, y+ry, x+w, y+h-ry)}"
        bot = f"M {x:.1f} {y+h-ry:.1f} C {x + w*0.25:.1f} {y+h+ry*0.75:.1f}, {x + w*0.75:.1f} {y+h+ry*0.75:.1f}, {x+w:.1f} {y+h-ry:.1f}"
        self.svg.append(f'<path d="{sides} {bot}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 52:.1f}" text-anchor="middle" fill="#18181b" font-family="Schibsted Grotesk, Inter, sans-serif" font-size="14.5" font-weight="700">{esc(title)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 73:.1f}" text-anchor="middle" fill="#3f3f46" font-family="Geist Mono, Menlo, monospace" font-size="11">{esc(sub1)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{y + 92:.1f}" text-anchor="middle" fill="#52525b" font-family="Geist Mono, Menlo, monospace" font-size="11">{esc(sub2)}</text>'
        )
        self.elements.append({
            "id": self._nid(), "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
            "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def diamond(self, cx: float, cy: float, w: float, h: float, fill: str, title: str, sub: str, stroke: str = "#1e1e1e") -> None:
        pts = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
        pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.svg.append(f'<polygon points="{pstr}" fill="{fill}"/>')
        d = " ".join(self._sketch_seg(pts[i][0], pts[i][1], pts[(i + 1) % 4][0], pts[(i + 1) % 4][1]) for i in range(4))
        self.svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.85" stroke-linecap="round"/>')
        self.svg.append(
            f'<text x="{cx:.1f}" y="{cy - 3:.1f}" text-anchor="middle" fill="#18181b" font-family="Schibsted Grotesk, Inter, sans-serif" font-size="13.8" font-weight="700">{esc(title)}</text>'
        )
        self.svg.append(
            f'<text x="{cx:.1f}" y="{cy + 16:.1f}" text-anchor="middle" fill="#3f3f46" font-family="Geist Mono, Menlo, monospace" font-size="10.4">{esc(sub)}</text>'
        )
        self.elements.append({
            "id": self._nid(), "type": "diamond", "x": cx - w / 2, "y": cy - h / 2, "width": w, "height": h,
            "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
            "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
            "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def arrow(self, pts: List[Tuple[float, float]], label: str = "", label_pos: Tuple[float, float] | None = None, color: str = "#334155", dashed: bool = False) -> None:
        segs = []
        for i in range(len(pts) - 1):
            segs.append(self._sketch_seg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], rough=0.75))
        dash_attr = ' stroke-dasharray="6 5"' if dashed else ""
        self.svg.append(
            f'<path d="{" ".join(segs)}" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round"{dash_attr}/>'
        )
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        ang = math.atan2(y2 - y1, x2 - x1)
        head = 10.0
        a1 = ang + math.pi * 0.82
        a2 = ang - math.pi * 0.82
        self.svg.append(
            f'<path d="M {x2 + head * math.cos(a1):.1f} {y2 + head * math.sin(a1):.1f} L {x2:.1f} {y2:.1f} '
            f'L {x2 + head * math.cos(a2):.1f} {y2 + head * math.sin(a2):.1f}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if label:
            lx, ly = label_pos if label_pos else ((pts[0][0] + pts[-1][0]) / 2.0, (pts[0][1] + pts[-1][1]) / 2.0 - 8.0)
            bw = max(56.0, len(label) * 6.3 + 12.0)
            self.svg.append(
                f'<rect x="{lx - bw / 2:.1f}" y="{ly - 12:.1f}" width="{bw:.1f}" height="17" rx="5" fill="#fcfcfa" fill-opacity="0.94" stroke="#e4e4e7" stroke-width="1"/>'
            )
            self.svg.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{color}" font-family="Geist Mono, Menlo, monospace" font-size="10.2" font-weight="600">{esc(label)}</text>'
            )

        base_x, base_y = pts[0]
        rel_pts = [[round(px - base_x, 1), round(py - base_y, 1)] for px, py in pts]
        self.elements.append({
            "id": self._nid(), "type": "arrow", "x": base_x, "y": base_y,
            "width": abs(pts[-1][0] - base_x) or 1, "height": abs(pts[-1][1] - base_y) or 1,
            "points": rel_pts, "strokeColor": color, "backgroundColor": "transparent",
            "strokeWidth": 2, "strokeStyle": "dashed" if dashed else "solid",
            "roughness": 1, "opacity": 100, "endArrowhead": "arrow",
            "seed": self.rng.randint(1, 99999), "version": 1, "versionNonce": 1, "isDeleted": False,
        })

    def render_svg(self, title: str, subtitle: str) -> str:
        header = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" role="img" aria-label="ApparelEval System Architecture">',
            '  <defs>',
            '    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">',
            '      <circle cx="2" cy="2" r="1" fill="#d4d4d8" opacity="0.7"/>',
            '    </pattern>',
            '  </defs>',
            f'  <rect width="{self.width}" height="{self.height}" rx="16" fill="#fcfcfa" stroke="#e4e4e7" stroke-width="1.5"/>',
            f'  <rect width="{self.width}" height="{self.height}" rx="16" fill="url(#dotGrid)"/>',
            f'  <text x="44" y="46" fill="#0f1424" font-family="Schibsted Grotesk, Inter, -apple-system, sans-serif" font-size="22" font-weight="700" letter-spacing="-0.02em">{esc(title)}</text>',
            f'  <text x="44" y="68" fill="#52525c" font-family="Geist Mono, Menlo, monospace" font-size="11.8">{esc(subtitle)}</text>',
        ]
        body = ["  " + line for line in self.svg]
        return "\n".join(header + body + ["</svg>"]) + "\n"

    def render_excalidraw(self) -> str:
        doc = {
            "type": "excalidraw",
            "version": 2,
            "source": "https://excalidraw.com",
            "elements": self.elements,
            "appState": {"gridSize": 24, "viewBackgroundColor": "#fcfcfa"},
            "files": {},
        }
        return json.dumps(doc, indent=2) + "\n"


def build_board() -> CleanExcalidrawBoard:
    b = CleanExcalidrawBoard(1600, 860, seed=307)

    # 5 clean architectural zones
    b.zone(36, 94, 294, 728, "01 · HF Catalog & Pixel Lab", "#1d2ff5", "#eef0ff")
    b.zone(364, 94, 304, 728, "02 · GenAI Serving Pareto", "#0f766e", "#f0fdfa")
    b.zone(702, 94, 412, 728, "03 · 4-Axis Multimodal Quality Gate", "#b45309", "#fffbeb")
    b.zone(1148, 94, 416, 356, "04 · Multi-Surface Policy Router", "#7c3aed", "#f5f3ff")
    b.zone(1148, 474, 416, 348, "05 · Serverless Edge & Bedrock", "#be123c", "#fff1f2")

    # Zone 1: Catalog & Pixel Lab
    b.cylinder(64, 148, 238, 134, "#dbeafe", "HF Fashion Parquet", "44,072 SKUs · 271.5 MB", "DuckDB rollup: 32.5 ms")
    b.box(64, 342, 238, 152, "#e0e7ff", "Pixel CIELAB Extractor", "White-backdrop filter", "sRGB -> D65 XYZ -> Lab", "1,760 img/s")
    b.box(64, 566, 238, 152, "#ede9fe", "Hybrid Catalog Index", "Lexical + CIEDE2000", "46 colours · 141 types", "p95: 1.78 ms")

    # Zone 2: GenAI Serving Pareto
    b.box(392, 148, 248, 144, "#ccfbf1", "20-Step Diffusion (FP16)", "p95 890 ms · $4,120 / 1M", "CLIP 96.4% · Win 94.2%", "Offline Ads Hero")
    b.box(392, 346, 248, 152, "#dcfce7", "8-Step Distilled (FP8)", "p95 285 ms · $1,340 / 1M", "CLIP 93.6% · Win 89.8%", "Pareto Knee · 3.12x")
    b.box(392, 566, 248, 152, "#fef9c3", "4-Step Consistency / LCM", "p95 138 ms · $620 / 1M", "CLIP 86.1% · Win 79.3%", "Chrome Hover Preview")

    # Zone 3: 4-Axis Quality Gate
    b.box(730, 148, 356, 132, "#fee2e2", "CIEDE2000 / CIE76 Guard", "Exact Lab drift vs real HF pixels", "Rejects shifts > 6.0 JND", "226K ops/s · p95 4us")
    b.box(730, 316, 356, 132, "#ffedd5", "Structured Feed Verifier", "articleType · baseColour · gender", "season · usage parity check", "5 Feed Axes")
    b.box(730, 484, 356, 132, "#fef3c7", "Logo & Anatomy Scanner", "Chest insignia · fabric weave", "Hand anatomy & occlusion", "Zero Brand Warp")
    b.diamond(908, 728, 286, 122, "#fde68a", "Quality Gate Verdict", "PASS / HOLD / BLOCK · 0.11ms")

    # Zone 4: Surface Policy Router
    b.box(1176, 148, 360, 122, "#ede9fe", "Shopping & Paid Ads", "Strict dE <= 6.0 · Attr >= 88", "Zero trademark distortion", "100% Drift Block")
    b.box(1176, 302, 360, 122, "#e0e7ff", "Search · YouTube · Chrome", "Surface-tiered JND caps", "YouTube lifestyle tolerance", "5-Surface Matrix")

    # Zone 5: Serverless Edge & Bedrock
    b.box(1176, 526, 360, 118, "#ffe4e6", "CloudFront + Private S3 OAC", "Clivo Light Studio + SVG Board", "24 real HF thumbs (27.6 KB)", "Edge HTTPS 200")
    b.box(1176, 676, 360, 122, "#fce7f3", "Lambda API + Bedrock Nova", "/api/gate/* · /api/catalog/*", "us.amazon.nova-lite-v1:0", "$0.00/mo Idle")

    # Clean orthogonal arrows (zero text intersections)
    b.arrow([(183, 282), (183, 342)], "2 shards", (183, 314), "#1d2ff5")
    b.arrow([(183, 494), (183, 566)], "Lab centroids", (183, 532), "#1d2ff5")
    b.arrow([(302, 418), (392, 418)], "SKU seed", (347, 405), "#0f766e")
    b.arrow([(640, 220), (730, 220)], "", None, "#0f766e")
    b.arrow([(640, 422), (730, 422)], "Candidate", (685, 409), "#b45309")
    b.arrow([(640, 642), (730, 550)], "", None, "#0f766e", dashed=True)
    b.arrow([(908, 280), (908, 316)], "", None, "#b45309")
    b.arrow([(908, 448), (908, 484)], "", None, "#b45309")
    b.arrow([(908, 616), (908, 667)], "4-axis score", (908, 644), "#b45309")

    # From Quality Gate Verdict -> Surface Router & Lambda Critique
    b.arrow([(1051, 728), (1118, 728), (1118, 210), (1176, 210)], "PASS", (1118, 260), "#7c3aed")
    b.arrow([(1118, 363), (1176, 363)], "", None, "#7c3aed")
    b.arrow([(1051, 738), (1176, 738)], "BLOCK/Critique", (1114, 760), "#be123c", dashed=True)
    b.arrow([(1356, 644), (1356, 676)], "/api/*", (1356, 662), "#be123c")

    return b


def main() -> None:
    board = build_board()
    svg_text = board.render_svg(
        "ApparelEval — Multimodal GenAI Shopping Quality Gate & Serving Pareto Studio",
        "Excalidraw System Board · Benchmarked on 44,072 HF Fashion SKUs (271.5 MB Parquet) · CIEDE2000 226K ops/s · Live Bedrock Nova Lite",
    )
    excalidraw_text = board.render_excalidraw()

    # Validate XML strictly before writing
    ET.fromstring(svg_text)

    for folder in (ROOT / "docs", ROOT / "web"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "architecture.svg").write_text(svg_text, encoding="utf-8")
        (folder / "architecture.excalidraw").write_text(excalidraw_text, encoding="utf-8")

    print(f"Validated and wrote Excalidraw architecture board ({len(svg_text):,} bytes SVG) to docs/ and web/")


if __name__ == "__main__":
    main()
