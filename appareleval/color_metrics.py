"""Exact sRGB <-> CIE XYZ (D65) <-> CIELAB (L*, a*, b*) and CIE76 / CIEDE2000 Color Fidelity Engine.

Measures garment color drift between ground-truth merchant catalog pixels and generated
virtual try-on or lifestyle ad variants. Rejects perceptual shifts above Delta-E > 6.0 JND.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Tuple

# CIE D65 standard illuminant reference white (2-degree observer)
_D65_XN = 0.95047
_D65_YN = 1.00000
_D65_ZN = 1.08883

# CIELAB piecewise constants
_EPSILON = 216.0 / 24389.0  # (6/29)^3
_KAPPA = 24389.0 / 27.0     # (29/3)^3

COLOR_DRIFT_REJECT_THRESHOLD = 6.0  # JND rejection boundary for Shopping surfaces


@dataclass(frozen=True)
class LabColor:
    L: float
    a: float
    b: float

    def to_dict(self) -> dict[str, float]:
        return {
            "L": round(self.L, 3),
            "a": round(self.a, 3),
            "b": round(self.b, 3),
        }


def _srgb_channel_to_linear(c_255: float) -> float:
    c = max(0.0, min(255.0, float(c_255))) / 255.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb_channel(c_lin: float) -> int:
    c = max(0.0, min(1.0, float(c_lin)))
    if c <= 0.0031308:
        v = 12.92 * c
    else:
        v = 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return int(round(max(0.0, min(1.0, v)) * 255.0))


def rgb_to_xyz(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Convert sRGB (0-255) to CIE XYZ (D65)."""
    r = _srgb_channel_to_linear(rgb[0])
    g = _srgb_channel_to_linear(rgb[1])
    b = _srgb_channel_to_linear(rgb[2])

    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    return (x, y, z)


def xyz_to_rgb(xyz: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Convert CIE XYZ (D65) back to clipped sRGB (0-255)."""
    x, y, z = xyz
    r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    b = x * 0.0556434 + y * -0.2040259 + z * 1.0572252
    return (
        _linear_to_srgb_channel(r),
        _linear_to_srgb_channel(g),
        _linear_to_srgb_channel(b),
    )


def _lab_f(t: float) -> float:
    if t > _EPSILON:
        return t ** (1.0 / 3.0)
    return (_KAPPA * t + 16.0) / 116.0


def _lab_f_inv(t: float) -> float:
    t3 = t ** 3
    if t3 > _EPSILON:
        return t3
    return (116.0 * t - 16.0) / _KAPPA


def rgb_to_lab(rgb: Tuple[float, float, float]) -> LabColor:
    """Convert sRGB (0-255) to CIELAB (L*, a*, b*) under D65."""
    x, y, z = rgb_to_xyz(rgb)
    fx = _lab_f(x / _D65_XN)
    fy = _lab_f(y / _D65_YN)
    fz = _lab_f(z / _D65_ZN)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return LabColor(L=L, a=a, b=b)


def lab_to_rgb(lab: LabColor) -> Tuple[int, int, int]:
    """Convert CIELAB (L*, a*, b*) under D65 back to sRGB (0-255)."""
    fy = (lab.L + 16.0) / 116.0
    fx = fy + (lab.a / 500.0)
    fz = fy - (lab.b / 200.0)

    x = _lab_f_inv(fx) * _D65_XN
    y = _lab_f_inv(fy) * _D65_YN
    z = _lab_f_inv(fz) * _D65_ZN
    return xyz_to_rgb((x, y, z))


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(hex_code: str) -> Tuple[int, int, int]:
    s = hex_code.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_code!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def delta_e_76(lab1: LabColor, lab2: LabColor) -> float:
    """Exact CIE76 Euclidean color difference in CIELAB space."""
    return math.sqrt(
        (lab1.L - lab2.L) ** 2 + (lab1.a - lab2.a) ** 2 + (lab1.b - lab2.b) ** 2
    )


def delta_e_2000(
    lab1: LabColor,
    lab2: LabColor,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> float:
    """Exact CIEDE2000 perceptual color difference (Sharma, Wu, Dalal 2005)."""
    L1, a1, b1 = lab1.L, lab1.a, lab1.b
    L2, a2, b2 = lab2.L, lab2.a, lab2.b

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)

    C_bar_7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar_7 / (C_bar_7 + 25.0 ** 7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)

    def _hue_angle_deg(b_val: float, a_p: float) -> float:
        if a_p == 0.0 and b_val == 0.0:
            return 0.0
        deg = math.degrees(math.atan2(b_val, a_p))
        return deg + 360.0 if deg < 0.0 else deg

    h1_p = _hue_angle_deg(b1, a1_p)
    h2_p = _hue_angle_deg(b2, a2_p)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    if C1_p * C2_p == 0.0:
        dh_p = 0.0
    else:
        diff_h = h2_p - h1_p
        if abs(diff_h) <= 180.0:
            dh_p = diff_h
        elif diff_h > 180.0:
            dh_p = diff_h - 360.0
        else:
            dh_p = diff_h + 360.0

    dH_p = 2.0 * math.sqrt(C1_p * C2_p) * math.sin(math.radians(dh_p / 2.0))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    if C1_p * C2_p == 0.0:
        h_bar_p = h1_p + h2_p
    else:
        if abs(h1_p - h2_p) <= 180.0:
            h_bar_p = 0.5 * (h1_p + h2_p)
        elif (h1_p + h2_p) < 360.0:
            h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
        else:
            h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p_7 = C_bar_p ** 7
    RC = 2.0 * math.sqrt(C_bar_p_7 / (C_bar_p_7 + 25.0 ** 7))

    L_bar_m50_sq = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L_bar_m50_sq) / math.sqrt(20.0 + L_bar_m50_sq)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -math.sin(math.radians(2.0 * d_theta)) * RC

    term_L = dL_p / (kL * SL)
    term_C = dC_p / (kC * SC)
    term_H = dH_p / (kH * SH)

    val = term_L ** 2 + term_C ** 2 + term_H ** 2 + RT * term_C * term_H
    return math.sqrt(max(0.0, val))


def classify_color_drift(delta_e: float, threshold: float = COLOR_DRIFT_REJECT_THRESHOLD) -> dict[str, object]:
    """Classify perceptual Delta-E drift against Shopping surface JND thresholds."""
    if delta_e <= 2.0:
        band = "imperceptible_studio_match"
        label = "Studio Match"
        passed = True
    elif delta_e <= threshold:
        band = "acceptable_lighting_variance"
        label = "Acceptable Variance"
        passed = True
    elif delta_e <= 12.0:
        band = "perceptible_color_drift"
        label = "Color Drift (Block)"
        passed = False
    else:
        band = "severe_hue_shift"
        label = "Severe Hue Hallucination"
        passed = False

    # Smooth score in [0, 100]: 100 at dE=0, ~74 at dE=6.0, drops rapidly above 6.0
    score = max(0.0, min(100.0, 100.0 * math.exp(-0.05 * delta_e)))
    return {
        "delta_e_2000": round(delta_e, 3),
        "threshold_jnd": threshold,
        "band": band,
        "label": label,
        "passed": passed,
        "fidelity_score": round(score, 2),
    }


def extract_dominant_garment_rgb(
    pixels: Iterable[Tuple[int, int, int]],
    fallback_rgb: Tuple[int, int, int] = (72, 84, 110),
) -> Tuple[Tuple[int, int, int], LabColor, float]:
    """Compute foreground garment dominant RGB & CIELAB centroid, ignoring white backdrop pixels.

    Returns (rgb_tuple, lab_centroid, foreground_ratio).
    """
    fg_r = 0.0
    fg_g = 0.0
    fg_b = 0.0
    fg_weight = 0.0
    total = 0
    fg_count = 0

    for r, g, b in pixels:
        total += 1
        # Exclude near-white studio backdrop (typical of catalog flat-lays)
        if r > 238 and g > 238 and b > 238:
            continue
        # Weight slightly by saturation so vivid garment dyes are preserved over grey shadows
        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / 255.0
        w = 1.0 + 1.5 * sat
        fg_r += r * w
        fg_g += g * w
        fg_b += b * w
        fg_weight += w
        fg_count += 1

    if fg_weight <= 0.0 or total == 0:
        return fallback_rgb, rgb_to_lab(fallback_rgb), 0.0

    dom_rgb = (
        int(round(fg_r / fg_weight)),
        int(round(fg_g / fg_weight)),
        int(round(fg_b / fg_weight)),
    )
    return dom_rgb, rgb_to_lab(dom_rgb), round(fg_count / max(1, total), 4)


def simulate_generated_variant_color(
    ground_truth_rgb: Tuple[int, int, int],
    perturbation: str,
    severity: float = 1.0,
) -> Tuple[Tuple[int, int, int], LabColor]:
    """Simulate a realistic try-on / lifestyle creative color shift in CIELAB space."""
    sev = max(0.2, min(2.0, float(severity)))
    base_lab = rgb_to_lab(ground_truth_rgb)

    if perturbation == "clean_tryon":
        # Subtle warm studio lighting variation: Delta-E ~1.3–2.1
        shifted = LabColor(
            L=max(2.0, min(98.0, base_lab.L + 1.1 * sev)),
            a=base_lab.a + 0.5 * sev,
            b=base_lab.b + 0.8 * sev,
        )
    elif perturbation == "lighting_drift":
        # Overexposed warm tungsten lifestyle cast: Delta-E ~7.5–9.5
        shifted = LabColor(
            L=max(4.0, min(96.0, base_lab.L + 7.2 * sev)),
            a=base_lab.a + 2.8 * sev,
            b=base_lab.b + 7.6 * sev,
        )
    elif perturbation == "color_shift":
        # Severe diffusion dye drift (e.g., Navy -> Teal or Red -> Orange): Delta-E ~14–22
        da = -15.5 * sev if base_lab.a >= 0 else 16.5 * sev
        db = 14.0 * sev if base_lab.b <= 0 else -15.0 * sev
        shifted = LabColor(
            L=max(6.0, min(94.0, base_lab.L + (5.5 * sev if base_lab.L < 50 else -6.5 * sev))),
            a=base_lab.a + da,
            b=base_lab.b + db,
        )
    elif perturbation == "attribute_mismatch":
        # Slight fabric tint drift alongside structured silhouette/collar error: Delta-E ~4.2
        shifted = LabColor(
            L=max(4.0, min(96.0, base_lab.L - 3.2 * sev)),
            a=base_lab.a + 2.6 * sev,
            b=base_lab.b - 2.4 * sev,
        )
    elif perturbation == "logo_hallucination":
        # Color holds within tolerance (Delta-E ~2.4) while graphic/logo artifacts fail
        shifted = LabColor(
            L=max(4.0, min(96.0, base_lab.L + 1.4 * sev)),
            a=base_lab.a - 1.2 * sev,
            b=base_lab.b + 1.5 * sev,
        )
    else:
        shifted = base_lab

    out_rgb = lab_to_rgb(shifted)
    return out_rgb, rgb_to_lab(out_rgb)
