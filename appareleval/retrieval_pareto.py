"""Visual-Color + Attribute Hybrid Catalog Retriever & Serving Quality-vs-Latency Pareto Optimizer."""

from __future__ import annotations

import math
from typing import Any

from appareleval.color_metrics import LabColor, delta_e_2000, hex_to_rgb, rgb_to_lab

# Serving profiles calibrated for Virtual Try-On & Lifestyle GenAI across GPU/TPU tiers
SERVING_PROFILES: list[dict[str, Any]] = [
    {
        "id": "diffusion_20_fp16",
        "name": "20-Step Diffusion (FP16)",
        "family": "Teacher Diffusion",
        "steps": 20,
        "precision": "FP16",
        "p50_latency_ms": 640,
        "p95_latency_ms": 890,
        "cost_per_1m_usd": 4120,
        "clip_attribute_alignment": 96.4,
        "color_gate_pass_rate": 97.8,
        "human_pref_win_rate": 94.2,
        "recommended_surfaces": ["Ads (Offline Batch)", "Merchant Catalog Hero"],
        "notes": "Highest garment weave and logo fidelity; best for async pre-rendered Ads assets.",
    },
    {
        "id": "dpm_12_bf16",
        "name": "12-Step DPM-Solver++ (BF16)",
        "family": "Fast ODE Sampler",
        "steps": 12,
        "precision": "BF16",
        "p50_latency_ms": 380,
        "p95_latency_ms": 520,
        "cost_per_1m_usd": 2480,
        "clip_attribute_alignment": 94.8,
        "color_gate_pass_rate": 95.6,
        "human_pref_win_rate": 91.5,
        "recommended_surfaces": ["YouTube Lifestyle", "Shopping Async"],
        "notes": "Cuts inference cost by 40% while retaining >95% color gate pass rate.",
    },
    {
        "id": "distilled_8_fp8",
        "name": "8-Step Distilled (FP8)",
        "family": "Progressive Distillation",
        "steps": 8,
        "precision": "FP8",
        "p50_latency_ms": 205,
        "p95_latency_ms": 285,
        "cost_per_1m_usd": 1340,
        "clip_attribute_alignment": 93.6,
        "color_gate_pass_rate": 94.1,
        "human_pref_win_rate": 89.8,
        "recommended_surfaces": ["Shopping Try-On", "Search Visual", "Ads Real-Time"],
        "notes": "Pareto knee: 3.1x faster than 20-step teacher with <2.8pp CLIP drop and 67% lower GPU spend.",
    },
    {
        "id": "adversarial_6_fp8",
        "name": "6-Step Adversarial Distill (FP8)",
        "family": "ADD / DMD2",
        "steps": 6,
        "precision": "FP8",
        "p50_latency_ms": 152,
        "p95_latency_ms": 210,
        "cost_per_1m_usd": 990,
        "clip_attribute_alignment": 91.2,
        "color_gate_pass_rate": 90.8,
        "human_pref_win_rate": 86.4,
        "recommended_surfaces": ["Search Carousel", "YouTube Shorts Ad"],
        "notes": "High-throughput fan-out tier for multi-variant dynamic ad creative serving.",
    },
    {
        "id": "lcm_4_int8",
        "name": "4-Step Consistency / LCM (INT8)",
        "family": "Consistency Model",
        "steps": 4,
        "precision": "INT8",
        "p50_latency_ms": 96,
        "p95_latency_ms": 138,
        "cost_per_1m_usd": 620,
        "clip_attribute_alignment": 86.1,
        "color_gate_pass_rate": 83.4,
        "human_pref_win_rate": 79.3,
        "recommended_surfaces": ["Chrome Side-Panel Preview", "Instant Hover"],
        "notes": "Sub-150ms interactive preview; pair with CIELAB post-transfer to hold Shopping dE < 6.0.",
    },
    {
        "id": "turbo_2_int8",
        "name": "2-Step Turbo Draft (INT8)",
        "family": "One/Two-Step Draft",
        "steps": 2,
        "precision": "INT8",
        "p50_latency_ms": 64,
        "p95_latency_ms": 88,
        "cost_per_1m_usd": 390,
        "clip_attribute_alignment": 74.5,
        "color_gate_pass_rate": 68.2,
        "human_pref_win_rate": 64.0,
        "recommended_surfaces": ["Internal Speculative Draft Only"],
        "notes": "Fails Shopping & Ads quality floor due to collar/logo artifacts and dye washout.",
    },
    {
        "id": "unoptimized_16_fp32",
        "name": "16-Step Unfused Baseline (FP32)",
        "family": "Unoptimized Reference",
        "steps": 16,
        "precision": "FP32",
        "p50_latency_ms": 790,
        "p95_latency_ms": 1120,
        "cost_per_1m_usd": 5380,
        "clip_attribute_alignment": 94.1,
        "color_gate_pass_rate": 95.0,
        "human_pref_win_rate": 90.8,
        "recommended_surfaces": ["Deprecated (Dominated)"],
        "notes": "Strictly dominated by 20-step FP16 and 12-step BF16 across both latency and quality.",
    },
]


def _tokenize(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text))
    return {tok for tok in cleaned.split() if len(tok) >= 2}


def hybrid_catalog_search(
    catalog: list[dict[str, Any]],
    query: str = "",
    target_hex: str | None = None,
    gender: str | None = None,
    category: str | None = None,
    season: str | None = None,
    usage: str | None = None,
    max_delta_e: float | None = None,
    limit: int = 24,
) -> dict[str, Any]:
    """Rank real HF apparel SKUs by hybrid attribute relevance + exact CIELAB Delta-E2000 proximity."""
    q_tokens = _tokenize(query)
    target_lab: LabColor | None = None
    if target_hex:
        try:
            target_lab = rgb_to_lab(hex_to_rgb(target_hex))
        except ValueError:
            target_lab = None

    scored: list[dict[str, Any]] = []
    for item in catalog:
        if gender and gender.lower() != "all" and str(item.get("gender", "")).lower() != gender.lower():
            continue
        if category and category.lower() != "all" and str(item.get("masterCategory", "")).lower() != category.lower():
            continue
        if season and season.lower() != "all" and str(item.get("season", "")).lower() != season.lower():
            continue
        if usage and usage.lower() != "all" and str(item.get("usage", "")).lower() != usage.lower():
            continue

        # Attribute / lexical score
        searchable = " ".join(
            str(item.get(k, ""))
            for k in (
                "productDisplayName",
                "articleType",
                "subCategory",
                "masterCategory",
                "baseColour",
                "gender",
                "season",
                "usage",
            )
        )
        doc_tokens = _tokenize(searchable)
        if q_tokens:
            overlap = len(q_tokens & doc_tokens)
            # Also allow substring matching for partial queries (e.g., "shoe", "navy")
            substr_hits = sum(1 for tok in q_tokens if tok in searchable.lower())
            lexical_score = min(1.0, (0.7 * overlap + 0.3 * substr_hits) / len(q_tokens))
        else:
            lexical_score = 1.0

        # Color Lab proximity score
        color_de: float | None = None
        color_score = 1.0
        if target_lab is not None:
            lab_dict = item.get("dominant_lab")
            if lab_dict:
                item_lab = LabColor(float(lab_dict["L"]), float(lab_dict["a"]), float(lab_dict["b"]))
            else:
                rgb = item.get("dominant_rgb", [80, 90, 110])
                item_lab = rgb_to_lab((rgb[0], rgb[1], rgb[2]))
            color_de = round(delta_e_2000(target_lab, item_lab), 2)
            if max_delta_e is not None and color_de > max_delta_e:
                continue
            color_score = math.exp(-0.045 * color_de)

        if q_tokens and target_lab is not None:
            hybrid_score = 0.55 * lexical_score + 0.45 * color_score
        elif target_lab is not None:
            hybrid_score = color_score
        else:
            hybrid_score = lexical_score

        if q_tokens and lexical_score == 0.0 and target_lab is None:
            continue

        enriched = dict(item)
        enriched["retrieval_score"] = round(hybrid_score * 100.0, 2)
        enriched["lexical_score"] = round(lexical_score * 100.0, 2)
        enriched["color_delta_e"] = color_de
        scored.append(enriched)

    scored.sort(
        key=lambda x: (
            -float(x["retrieval_score"]),
            float(x["color_delta_e"]) if x["color_delta_e"] is not None else 999.0,
            int(x.get("id", 0)),
        )
    )
    return {
        "total_matched": len(scored),
        "returned": min(limit, len(scored)),
        "query": query,
        "target_hex": target_hex,
        "results": scored[: max(1, min(100, int(limit)))],
    }


def compute_pareto_frontier(
    profiles: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Mark Pareto-optimal serving configs (minimize p95_latency_ms & cost, maximize win_rate & alignment)."""
    items = [dict(p) for p in (profiles or SERVING_PROFILES)]
    for candidate in items:
        dominated = False
        for other in items:
            if other["id"] == candidate["id"]:
                continue
            better_or_eq = (
                other["p95_latency_ms"] <= candidate["p95_latency_ms"]
                and other["cost_per_1m_usd"] <= candidate["cost_per_1m_usd"]
                and other["human_pref_win_rate"] >= candidate["human_pref_win_rate"]
                and other["clip_attribute_alignment"] >= candidate["clip_attribute_alignment"]
            )
            strictly_better = (
                other["p95_latency_ms"] < candidate["p95_latency_ms"]
                or other["cost_per_1m_usd"] < candidate["cost_per_1m_usd"]
                or other["human_pref_win_rate"] > candidate["human_pref_win_rate"]
                or other["clip_attribute_alignment"] > candidate["clip_attribute_alignment"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        candidate["pareto_optimal"] = not dominated
        # Efficiency index: quality win rate per $1,000 per 1M impressions
        candidate["quality_per_k_usd"] = round(
            candidate["human_pref_win_rate"] / (candidate["cost_per_1m_usd"] / 1000.0), 2
        )
    items.sort(key=lambda x: x["p95_latency_ms"])
    return items


def recommend_serving_profile(
    max_p95_ms: float = 320.0,
    min_win_rate: float = 85.0,
    min_color_pass_rate: float = 90.0,
) -> dict[str, Any]:
    """Select the highest-quality Pareto-optimal serving profile within SLA latency & quality floors."""
    frontier = compute_pareto_frontier()
    feasible = [
        p
        for p in frontier
        if p["pareto_optimal"]
        and p["p95_latency_ms"] <= max_p95_ms
        and p["human_pref_win_rate"] >= min_win_rate
        and p["color_gate_pass_rate"] >= min_color_pass_rate
    ]
    if feasible:
        feasible.sort(key=lambda x: (-x["human_pref_win_rate"], x["cost_per_1m_usd"]))
        chosen = feasible[0]
        status = "OPTIMAL_SLA_MATCH"
    else:
        # Closest Pareto-optimal profile by normalized distance to SLA
        optimal_only = [p for p in frontier if p["pareto_optimal"]]
        optimal_only.sort(
            key=lambda x: (
                max(0.0, x["p95_latency_ms"] - max_p95_ms) / 100.0
                + max(0.0, min_win_rate - x["human_pref_win_rate"]) * 0.5
                + max(0.0, min_color_pass_rate - x["color_gate_pass_rate"]) * 0.5
            )
        )
        chosen = optimal_only[0]
        status = "CLOSEST_PARETO_FALLBACK"

    teacher = next(p for p in frontier if p["id"] == "diffusion_20_fp16")
    return {
        "status": status,
        "constraints": {
            "max_p95_ms": max_p95_ms,
            "min_win_rate": min_win_rate,
            "min_color_pass_rate": min_color_pass_rate,
        },
        "recommended": chosen,
        "vs_20step_teacher": {
            "latency_speedup_x": round(teacher["p95_latency_ms"] / chosen["p95_latency_ms"], 2),
            "cost_savings_pct": round(
                (1.0 - chosen["cost_per_1m_usd"] / teacher["cost_per_1m_usd"]) * 100.0, 1
            ),
            "win_rate_delta_pp": round(
                chosen["human_pref_win_rate"] - teacher["human_pref_win_rate"], 1
            ),
        },
        "frontier": frontier,
    }
