"""Unit & integration test suite for ApparelEval."""

from __future__ import annotations

import json
import os
import unittest

os.environ["APPARELEVAL_DISABLE_BEDROCK"] = "1"

from appareleval.color_metrics import (
    LabColor,
    classify_color_drift,
    delta_e_76,
    delta_e_2000,
    extract_dominant_garment_rgb,
    hex_to_rgb,
    lab_to_rgb,
    rgb_to_hex,
    rgb_to_lab,
    simulate_generated_variant_color,
)
from appareleval.quality_gate import evaluate_candidate
from appareleval.retrieval_pareto import (
    compute_pareto_frontier,
    hybrid_catalog_search,
    recommend_serving_profile,
)
from appareleval.server import handle_api_request, lambda_handler, load_catalog_data


class TestColorMetrics(unittest.TestCase):
    def test_srgb_lab_roundtrip(self) -> None:
        for rgb in [(0, 0, 0), (255, 255, 255), (29, 47, 245), (176, 42, 55), (42, 130, 95)]:
            lab = rgb_to_lab(rgb)
            back = lab_to_rgb(lab)
            for orig, rec in zip(rgb, back):
                self.assertLessEqual(abs(orig - rec), 1)

    def test_ciede2000_sharma_reference_pair(self) -> None:
        # Sharma, Wu, Dalal (2005) Table 1 Pair #1: exact reference value = 2.0425
        lab1 = LabColor(50.0, 2.6772, -79.7751)
        lab2 = LabColor(50.0, 0.0, -82.7485)
        de = delta_e_2000(lab1, lab2)
        self.assertAlmostEqual(de, 2.0425, places=3)

    def test_cie76_zero_for_identical(self) -> None:
        lab = rgb_to_lab((45, 78, 120))
        self.assertEqual(delta_e_76(lab, lab), 0.0)
        self.assertEqual(delta_e_2000(lab, lab), 0.0)

    def test_jnd_threshold_rejection(self) -> None:
        ok = classify_color_drift(3.2)
        self.assertTrue(ok["passed"])
        fail = classify_color_drift(6.8)
        self.assertFalse(fail["passed"])

    def test_dominant_rgb_ignores_white_backdrop(self) -> None:
        pixels = [(255, 255, 255)] * 80 + [(20, 60, 160)] * 20
        dom_rgb, _, fg_ratio = extract_dominant_garment_rgb(pixels)
        self.assertAlmostEqual(fg_ratio, 0.2, places=2)
        self.assertEqual(dom_rgb, (20, 60, 160))

    def test_hex_roundtrip_and_perturbation(self) -> None:
        rgb = hex_to_rgb("#1d2ff5")
        self.assertEqual(rgb_to_hex(rgb), "#1d2ff5")
        _, shifted_lab = simulate_generated_variant_color(rgb, "color_shift")
        de = delta_e_2000(rgb_to_lab(rgb), shifted_lab)
        self.assertGreater(de, 6.0)


class TestQualityGate(unittest.TestCase):
    def setUp(self) -> None:
        data = load_catalog_data()
        self.skus = data["gallery_skus"]
        self.assertGreaterEqual(len(self.skus), 24)
        self.sample_sku = self.skus[0]

    def test_clean_tryon_passes_all_surfaces(self) -> None:
        res = evaluate_candidate(self.sample_sku, perturbation="clean_tryon")
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["axes"]["surface_policy"]["eligible_count"], 5)
        self.assertLessEqual(res["axes"]["color_fidelity"]["delta_e_2000"], 6.0)

    def test_color_shift_blocks_shopping_and_ads(self) -> None:
        res = evaluate_candidate(self.sample_sku, perturbation="color_shift")
        self.assertEqual(res["verdict"], "BLOCK")
        self.assertGreater(res["axes"]["color_fidelity"]["delta_e_2000"], 6.0)
        self.assertFalse(res["axes"]["surface_policy"]["surfaces"]["Shopping"]["eligible"])
        self.assertFalse(res["axes"]["surface_policy"]["surfaces"]["Ads"]["eligible"])

    def test_attribute_mismatch_fails_feed_consistency(self) -> None:
        res = evaluate_candidate(self.sample_sku, perturbation="attribute_mismatch")
        self.assertEqual(res["verdict"], "BLOCK")
        self.assertFalse(res["axes"]["attribute_consistency"]["passed"])
        self.assertIn("articleType", res["axes"]["attribute_consistency"]["mismatched_fields"])

    def test_logo_hallucination_fails_artifact_check_despite_valid_color(self) -> None:
        res = evaluate_candidate(self.sample_sku, perturbation="logo_hallucination")
        self.assertEqual(res["verdict"], "BLOCK")
        self.assertTrue(res["axes"]["color_fidelity"]["passed"])
        self.assertFalse(res["axes"]["artifact_integrity"]["passed"])
        self.assertFalse(res["axes"]["surface_policy"]["surfaces"]["Ads"]["eligible"])

    def test_lighting_drift_blocks_shopping(self) -> None:
        res = evaluate_candidate(self.sample_sku, perturbation="lighting_drift")
        self.assertFalse(res["axes"]["surface_policy"]["surfaces"]["Shopping"]["eligible"])
        self.assertGreater(res["axes"]["color_fidelity"]["delta_e_2000"], 6.0)


class TestRetrievalAndPareto(unittest.TestCase):
    def setUp(self) -> None:
        self.skus = load_catalog_data()["gallery_skus"]

    def test_hybrid_search_by_query_and_color(self) -> None:
        res = hybrid_catalog_search(self.skus, query="shoes", target_hex="#25488e", limit=10)
        self.assertGreater(res["total_matched"], 0)
        self.assertIsNotNone(res["results"][0]["color_delta_e"])
        # Results sorted descending by retrieval_score
        scores = [r["retrieval_score"] for r in res["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_pareto_frontier_detects_dominated_baseline(self) -> None:
        frontier = compute_pareto_frontier()
        by_id = {p["id"]: p for p in frontier}
        self.assertFalse(by_id["unoptimized_16_fp32"]["pareto_optimal"])
        self.assertTrue(by_id["distilled_8_fp8"]["pareto_optimal"])
        self.assertTrue(by_id["diffusion_20_fp16"]["pareto_optimal"])
        self.assertTrue(by_id["lcm_4_int8"]["pareto_optimal"])

    def test_pareto_recommendation_under_interactive_sla(self) -> None:
        rec = recommend_serving_profile(max_p95_ms=320.0, min_win_rate=85.0, min_color_pass_rate=90.0)
        self.assertEqual(rec["status"], "OPTIMAL_SLA_MATCH")
        self.assertEqual(rec["recommended"]["id"], "distilled_8_fp8")
        self.assertGreater(rec["vs_20step_teacher"]["latency_speedup_x"], 3.0)


class TestApiAndLambdaHandler(unittest.TestCase):
    def test_health_and_overview_routes(self) -> None:
        status, health = handle_api_request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["total_skus"], 44072)

        status, overview = handle_api_request("GET", "/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(len(overview["gallery_skus"]), 24)
        self.assertEqual(len(overview["surfaces"]), 5)

    def test_lambda_handler_evaluate_and_critique(self) -> None:
        first_id = load_catalog_data()["gallery_skus"][0]["id"]
        ev_resp = lambda_handler(
            {
                "requestContext": {"http": {"method": "POST"}},
                "rawPath": "/api/gate/evaluate",
                "body": json.dumps({"sku_id": first_id, "perturbation": "color_shift"}),
            }
        )
        self.assertEqual(ev_resp["statusCode"], 200)
        ev_body = json.loads(ev_resp["body"])
        self.assertEqual(ev_body["verdict"], "BLOCK")

        cr_resp = lambda_handler(
            {
                "requestContext": {"http": {"method": "POST"}},
                "rawPath": "/api/gate/critique",
                "body": json.dumps({"sku_id": first_id, "perturbation": "clean_tryon"}),
            }
        )
        self.assertEqual(cr_resp["statusCode"], 200)
        cr_body = json.loads(cr_resp["body"])
        self.assertEqual(cr_body["critique"]["verdict"], "PASS")
        self.assertEqual(cr_body["critique"]["source"], "deterministic_policy_engine")


if __name__ == "__main__":
    unittest.main()
