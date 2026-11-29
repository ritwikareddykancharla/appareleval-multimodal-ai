"""Production Multimodal GenAI Shopping Quality Gate.

Scores generated virtual try-on and lifestyle ad creatives across 4 production axes:
1. Color Fidelity (CIEDE2000 & CIE76 Delta-E from real HF pixel Lab centroid, reject > 6.0 JND)
2. Structured Attribute Consistency (articleType, baseColour, gender, season, usage)
3. Logo / Pattern / Anatomy Artifact Check
4. Surface Policy Compliance (Search, Shopping, Ads, YouTube, Chrome)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from appareleval.color_metrics import (
    COLOR_DRIFT_REJECT_THRESHOLD,
    LabColor,
    classify_color_drift,
    delta_e_76,
    delta_e_2000,
    hex_to_rgb,
    rgb_to_hex,
    rgb_to_lab,
    simulate_generated_variant_color,
)

SURFACES = ("Search", "Shopping", "Ads", "YouTube", "Chrome")

PERTURBATION_MODES: dict[str, dict[str, Any]] = {
    "clean_tryon": {
        "label": "Clean Try-On",
        "description": "Calibrated diffusion try-on preserving merchant dye, silhouette, and brand insignia.",
        "attribute_drift": {},
        "artifact_signals": {
            "logo_warp_score": 0.04,
            "pattern_seam_score": 0.05,
            "anatomy_hand_score": 0.03,
            "garment_occlusion_score": 0.04,
        },
        "policy_flags": [],
    },
    "color_shift": {
        "label": "Color Shift",
        "description": "Diffusion dye drift alters garment hue beyond perceptual JND (> 6.0 Delta-E).",
        "attribute_drift": {"baseColour": "Drifted Hue"},
        "artifact_signals": {
            "logo_warp_score": 0.08,
            "pattern_seam_score": 0.14,
            "anatomy_hand_score": 0.05,
            "garment_occlusion_score": 0.07,
        },
        "policy_flags": ["MERCHANT_COLOR_MISMATCH"],
    },
    "attribute_mismatch": {
        "label": "Attribute Mismatch",
        "description": "Generated silhouette violates feed attributes (e.g., sleeve length, collar, or seasonality).",
        "attribute_drift": {
            "articleType": "Altered Silhouette",
            "season": "Off-Season Layering",
            "usage": "Mismatched Context",
        },
        "artifact_signals": {
            "logo_warp_score": 0.12,
            "pattern_seam_score": 0.28,
            "anatomy_hand_score": 0.09,
            "garment_occlusion_score": 0.18,
        },
        "policy_flags": ["FEED_ATTRIBUTE_CONFLICT"],
    },
    "logo_hallucination": {
        "label": "Logo Hallucination",
        "description": "Garment color passes JND, but text/logo insignia and hand anatomy exhibit generative artifacts.",
        "attribute_drift": {},
        "artifact_signals": {
            "logo_warp_score": 0.82,
            "pattern_seam_score": 0.64,
            "anatomy_hand_score": 0.71,
            "garment_occlusion_score": 0.45,
        },
        "policy_flags": ["TRADEMARK_DISTORTION", "ANATOMY_ARTIFACT"],
    },
    "lighting_drift": {
        "label": "Lighting Drift",
        "description": "Heavy warm tungsten lifestyle cast pushes garment luminance/chroma past Shopping JND.",
        "attribute_drift": {},
        "artifact_signals": {
            "logo_warp_score": 0.11,
            "pattern_seam_score": 0.16,
            "anatomy_hand_score": 0.06,
            "garment_occlusion_score": 0.12,
        },
        "policy_flags": ["EXPOSURE_COLOR_CAST"],
    },
}

# Surface-specific production gates mirroring multi-surface Google Shopping & Ads policies
SURFACE_POLICIES: dict[str, dict[str, Any]] = {
    "Shopping": {
        "max_delta_e": 6.0,
        "min_attribute_score": 88.0,
        "min_artifact_score": 85.0,
        "strict_policy": True,
        "rationale": "Merchant product cards demand strict garment dye & feed fidelity.",
    },
    "Ads": {
        "max_delta_e": 6.0,
        "min_attribute_score": 90.0,
        "min_artifact_score": 88.0,
        "strict_policy": True,
        "rationale": "Paid Shopping & Demand Gen creatives enforce zero brand-logo distortion.",
    },
    "Search": {
        "max_delta_e": 6.5,
        "min_attribute_score": 85.0,
        "min_artifact_score": 82.0,
        "strict_policy": True,
        "rationale": "Visual Search try-on cards require accurate silhouette and clean anatomy.",
    },
    "YouTube": {
        "max_delta_e": 7.8,
        "min_attribute_score": 82.0,
        "min_artifact_score": 80.0,
        "strict_policy": False,
        "rationale": "Lifestyle video thumbnails tolerate mild ambient lighting cast if silhouette holds.",
    },
    "Chrome": {
        "max_delta_e": 6.5,
        "min_attribute_score": 85.0,
        "min_artifact_score": 80.0,
        "strict_policy": True,
        "rationale": "In-browser Shopping assistant side-panel previews require faithful merchant match.",
    },
}


@dataclass(frozen=True)
class GateConfig:
    delta_e_threshold: float = COLOR_DRIFT_REJECT_THRESHOLD
    min_attribute_score: float = 85.0
    min_artifact_score: float = 82.0
    min_composite_pass: float = 84.0


def evaluate_attribute_consistency(
    sku: dict[str, Any],
    predicted_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify generated creative against structured merchant catalog fields."""
    fields = ("articleType", "baseColour", "gender", "season", "usage")
    weights = {
        "articleType": 0.30,
        "baseColour": 0.25,
        "gender": 0.15,
        "season": 0.15,
        "usage": 0.15,
    }
    overrides = predicted_overrides or {}
    checks: list[dict[str, Any]] = []
    weighted_match = 0.0

    for field in fields:
        expected = str(sku.get(field) or "Unspecified")
        observed = str(overrides.get(field, expected))
        matched = expected.strip().lower() == observed.strip().lower()
        if matched:
            weighted_match += weights[field]
        checks.append(
            {
                "field": field,
                "expected": expected,
                "observed": observed,
                "matched": matched,
                "weight": weights[field],
            }
        )

    score = round(weighted_match * 100.0, 2)
    mismatches = [c["field"] for c in checks if not c["matched"]]
    return {
        "score": score,
        "passed": score >= 85.0,
        "mismatched_fields": mismatches,
        "checks": checks,
    }


def evaluate_artifact_integrity(signals: dict[str, float]) -> dict[str, Any]:
    """Score logo warp, pattern seam discontinuities, hand anatomy, and garment occlusion."""
    logo = max(0.0, min(1.0, float(signals.get("logo_warp_score", 0.05))))
    pattern = max(0.0, min(1.0, float(signals.get("pattern_seam_score", 0.05))))
    anatomy = max(0.0, min(1.0, float(signals.get("anatomy_hand_score", 0.04))))
    occlusion = max(0.0, min(1.0, float(signals.get("garment_occlusion_score", 0.05))))

    # Weighted defect severity; logo and anatomy defects carry steepest penalty
    defect_index = 0.35 * logo + 0.25 * pattern + 0.25 * anatomy + 0.15 * occlusion
    score = round(max(0.0, min(100.0, (1.0 - defect_index) * 100.0)), 2)

    flags: list[str] = []
    if logo >= 0.35:
        flags.append("Logo/text warping detected on chest or label region")
    if pattern >= 0.35:
        flags.append("Fabric weave or seam discontinuity across torso fold")
    if anatomy >= 0.35:
        flags.append("Hand/limb anatomy artifact near cuff or hem boundary")
    if occlusion >= 0.35:
        flags.append("Garment silhouette occlusion bleeding into background")

    passed = score >= 82.0 and logo < 0.35 and anatomy < 0.35
    return {
        "score": score,
        "passed": passed,
        "sub_metrics": {
            "logo_integrity": round((1.0 - logo) * 100.0, 1),
            "pattern_continuity": round((1.0 - pattern) * 100.0, 1),
            "anatomy_realism": round((1.0 - anatomy) * 100.0, 1),
            "occlusion_cleanliness": round((1.0 - occlusion) * 100.0, 1),
        },
        "defect_flags": flags,
    }


def evaluate_surface_policies(
    delta_e: float,
    attribute_score: float,
    artifact_score: float,
    policy_flags: list[str],
) -> dict[str, Any]:
    """Determine deployment eligibility across Search, Shopping, Ads, YouTube, and Chrome."""
    surface_results: dict[str, dict[str, Any]] = {}
    eligible_count = 0

    for surface in SURFACES:
        spec = SURFACE_POLICIES[surface]
        reasons: list[str] = []
        if delta_e > spec["max_delta_e"]:
            reasons.append(f"Delta-E {delta_e:.2f} > {spec['max_delta_e']:.1f} JND cap")
        if attribute_score < spec["min_attribute_score"]:
            reasons.append(f"Attribute {attribute_score:.1f} < {spec['min_attribute_score']:.0f}")
        if artifact_score < spec["min_artifact_score"]:
            reasons.append(f"Artifact {artifact_score:.1f} < {spec['min_artifact_score']:.0f}")
        if spec["strict_policy"] and "TRADEMARK_DISTORTION" in policy_flags:
            reasons.append("Trademark/logo distortion violates Ads & Shopping brand safety")

        eligible = len(reasons) == 0
        if eligible:
            eligible_count += 1
        surface_results[surface] = {
            "eligible": eligible,
            "status": "ELIGIBLE" if eligible else "BLOCKED",
            "max_delta_e": spec["max_delta_e"],
            "reasons": reasons,
            "rationale": spec["rationale"],
        }

    policy_score = round((eligible_count / len(SURFACES)) * 100.0, 2)
    return {
        "score": policy_score,
        "eligible_surfaces": [s for s in SURFACES if surface_results[s]["eligible"]],
        "blocked_surfaces": [s for s in SURFACES if not surface_results[s]["eligible"]],
        "eligible_count": eligible_count,
        "total_surfaces": len(SURFACES),
        "surfaces": surface_results,
        "policy_flags": list(policy_flags),
    }


def evaluate_candidate(
    sku: dict[str, Any],
    perturbation: str = "clean_tryon",
    severity: float = 1.0,
    custom_candidate_hex: str | None = None,
    config: GateConfig | None = None,
) -> dict[str, Any]:
    """Run the 4-axis ApparelEval Quality Gate on a real HF SKU and perturbation scenario."""
    cfg = config or GateConfig()
    mode = perturbation if perturbation in PERTURBATION_MODES else "clean_tryon"
    spec = PERTURBATION_MODES[mode]

    # Ground-truth RGB & CIELAB centroid computed from real HF product pixels
    if "dominant_rgb" in sku and len(sku["dominant_rgb"]) == 3:
        src_rgb = (int(sku["dominant_rgb"][0]), int(sku["dominant_rgb"][1]), int(sku["dominant_rgb"][2]))
    elif "dominant_hex" in sku:
        src_rgb = hex_to_rgb(str(sku["dominant_hex"]))
    else:
        src_rgb = (62, 82, 118)
    src_lab = rgb_to_lab(src_rgb)
    src_hex = rgb_to_hex(src_rgb)

    if custom_candidate_hex:
        cand_rgb = hex_to_rgb(custom_candidate_hex)
        cand_lab = rgb_to_lab(cand_rgb)
    else:
        cand_rgb, cand_lab = simulate_generated_variant_color(src_rgb, mode, severity=severity)
    cand_hex = rgb_to_hex(cand_rgb)

    de2000 = delta_e_2000(src_lab, cand_lab)
    de76 = delta_e_76(src_lab, cand_lab)
    color_eval = classify_color_drift(de2000, threshold=cfg.delta_e_threshold)
    color_eval["delta_e_76"] = round(de76, 3)
    color_eval["source_rgb"] = list(src_rgb)
    color_eval["source_hex"] = src_hex
    color_eval["source_lab"] = src_lab.to_dict()
    color_eval["candidate_rgb"] = list(cand_rgb)
    color_eval["candidate_hex"] = cand_hex
    color_eval["candidate_lab"] = cand_lab.to_dict()
    color_eval["delta_lab"] = {
        "dL": round(cand_lab.L - src_lab.L, 2),
        "da": round(cand_lab.a - src_lab.a, 2),
        "db": round(cand_lab.b - src_lab.b, 2),
    }

    # Scale artifact severity proportionally for non-clean perturbations
    scaled_signals = {
        k: (v if mode == "clean_tryon" else min(0.98, v * max(0.5, min(1.5, severity))))
        for k, v in spec["artifact_signals"].items()
    }
    attr_overrides = dict(spec["attribute_drift"])
    if de2000 > cfg.delta_e_threshold and "baseColour" not in attr_overrides:
        attr_overrides["baseColour"] = f"Color Drift (dE {de2000:.1f})"

    attr_eval = evaluate_attribute_consistency(sku, predicted_overrides=attr_overrides)
    artifact_eval = evaluate_artifact_integrity(scaled_signals)

    policy_flags = list(spec["policy_flags"])
    if de2000 > cfg.delta_e_threshold and "MERCHANT_COLOR_MISMATCH" not in policy_flags:
        policy_flags.append("MERCHANT_COLOR_MISMATCH")

    surface_eval = evaluate_surface_policies(
        delta_e=de2000,
        attribute_score=float(attr_eval["score"]),
        artifact_score=float(artifact_eval["score"]),
        policy_flags=policy_flags,
    )

    composite = round(
        0.35 * float(color_eval["fidelity_score"])
        + 0.25 * float(attr_eval["score"])
        + 0.25 * float(artifact_eval["score"])
        + 0.15 * float(surface_eval["score"]),
        2,
    )

    hard_fail = (
        not bool(color_eval["passed"])
        or not bool(attr_eval["passed"])
        or not bool(artifact_eval["passed"])
        or not surface_eval["surfaces"]["Shopping"]["eligible"]
    )
    if not hard_fail and composite >= cfg.min_composite_pass:
        verdict = "PASS"
    elif surface_eval["eligible_count"] > 0 and not (
        "TRADEMARK_DISTORTION" in policy_flags or de2000 > 10.0
    ):
        verdict = "CONDITIONAL_REVIEW"
    else:
        verdict = "BLOCK"

    remediations: list[str] = []
    if not color_eval["passed"]:
        remediations.append(
            f"Apply CIELAB histogram color-transfer lock (dE00={de2000:.2f} exceeds {cfg.delta_e_threshold:.1f} JND)."
        )
    if not attr_eval["passed"]:
        remediations.append(
            f"Re-condition garment control mask on feed attributes: {', '.join(attr_eval['mismatched_fields'])}."
        )
    if not artifact_eval["passed"]:
        remediations.append(
            "Route candidate to higher-step 8-step distilled checkpoint with chest-logo ROI preservation."
        )
    if not remediations:
        remediations.append(
            "Cleared for automated promotion across Search, Shopping, Ads, YouTube, and Chrome."
        )

    return {
        "sku": {
            "id": sku.get("id"),
            "productDisplayName": sku.get("productDisplayName"),
            "masterCategory": sku.get("masterCategory"),
            "subCategory": sku.get("subCategory"),
            "articleType": sku.get("articleType"),
            "baseColour": sku.get("baseColour"),
            "gender": sku.get("gender"),
            "season": sku.get("season"),
            "usage": sku.get("usage"),
            "year": sku.get("year"),
            "thumb": sku.get("thumb"),
        },
        "perturbation": mode,
        "perturbation_label": spec["label"],
        "perturbation_description": spec["description"],
        "severity": round(float(severity), 2),
        "verdict": verdict,
        "composite_score": composite,
        "axes": {
            "color_fidelity": color_eval,
            "attribute_consistency": attr_eval,
            "artifact_integrity": artifact_eval,
            "surface_policy": surface_eval,
        },
        "remediations": remediations,
    }
