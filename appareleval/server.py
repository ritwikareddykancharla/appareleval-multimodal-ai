"""ApparelEval HTTP Server & AWS Lambda Origin Handler.

Endpoints:
- GET  /api/health
- GET  /api/overview
- POST /api/catalog/search
- POST /api/gate/evaluate
- POST /api/gate/critique       (Live Amazon Bedrock us.amazon.nova-lite-v1:0 + deterministic fallback)
- POST /api/pareto/recommend
"""

from __future__ import annotations

import json
import mimetypes
import os
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from appareleval.quality_gate import PERTURBATION_MODES, SURFACES, evaluate_candidate
from appareleval.retrieval_pareto import (
    compute_pareto_frontier,
    hybrid_catalog_search,
    recommend_serving_profile,
)

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
CATALOG_PATH = PACKAGE_DIR / "catalog_data.json"
BENCHMARK_PATH = PACKAGE_DIR / "benchmark_results.json"
WEB_DIR = ROOT_DIR / "web"

BEDROCK_MODEL_ID = os.environ.get("APPARELEVAL_BEDROCK_MODEL", "us.amazon.nova-lite-v1:0")
BEDROCK_REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-west-2"))


@lru_cache(maxsize=1)
def load_catalog_data() -> dict[str, Any]:
    if not CATALOG_PATH.exists():
        return {
            "dataset": {
                "repo_id": "ashraq/fashion-product-images-small",
                "total_skus": 44072,
                "gallery_count": 0,
            },
            "rollups": {},
            "gallery_skus": [],
        }
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_benchmark_data() -> dict[str, Any]:
    if BENCHMARK_PATH.exists():
        return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    return {}


def _find_sku(sku_id: int | str | None) -> dict[str, Any]:
    data = load_catalog_data()
    skus = data.get("gallery_skus", [])
    if not skus:
        raise KeyError("Catalog gallery is empty")
    if sku_id is not None:
        target = str(sku_id)
        for item in skus:
            if str(item.get("id")) == target:
                return item
    return skus[0]


def _deterministic_policy_critique(evaluation: dict[str, Any]) -> dict[str, Any]:
    sku = evaluation["sku"]
    axes = evaluation["axes"]
    color = axes["color_fidelity"]
    attr = axes["attribute_consistency"]
    art = axes["artifact_integrity"]
    surf = axes["surface_policy"]
    verdict = evaluation["verdict"]

    findings: list[str] = []
    if not color["passed"]:
        findings.append(
            f"Perceptual color shift reaches dE00={color['delta_e_2000']:.2f} "
            f"(source {color['source_hex']} -> candidate {color['candidate_hex']}), breaching the 6.0 JND Shopping guard."
        )
    else:
        findings.append(
            f"Garment chromaticity holds within Shopping tolerance at dE00={color['delta_e_2000']:.2f} "
            f"(dL={color['delta_lab']['dL']:+.1f}, da={color['delta_lab']['da']:+.1f}, db={color['delta_lab']['db']:+.1f})."
        )

    if attr["mismatched_fields"]:
        findings.append(
            f"Merchant feed mismatch on {', '.join(attr['mismatched_fields'])} degrades structured product consistency ({attr['score']:.1f}/100)."
        )
    else:
        findings.append(
            f"All 5 structured catalog fields ({sku.get('articleType')}, {sku.get('baseColour')}, {sku.get('gender')}, {sku.get('season')}, {sku.get('usage')}) align cleanly."
        )

    if art["defect_flags"]:
        findings.append("Artifact scanner flagged: " + "; ".join(art["defect_flags"]) + ".")
    else:
        findings.append(
            f"Insignia, weave seams, and hand anatomy pass cleanly ({art['score']:.1f}/100)."
        )

    if verdict == "PASS":
        summary = (
            f"APPROVED for multi-surface rollout across all {surf['eligible_count']}/5 surfaces "
            f"(Search, Shopping, Ads, YouTube, Chrome). Composite score {evaluation['composite_score']:.1f}/100."
        )
        serving_action = "Promote via 8-step Distilled (FP8) tier at 285 ms p95."
    elif verdict == "CONDITIONAL_REVIEW":
        summary = (
            f"CONDITIONAL HOLD: Eligible on {', '.join(surf['eligible_surfaces']) or 'no surfaces'} "
            f"but blocked on {', '.join(surf['blocked_surfaces'])}. Requires CIELAB color lock before Paid Ads promotion."
        )
        serving_action = "Apply Lab color-transfer post-processor or re-sample with 12-step DPM-Solver++."
    else:
        summary = (
            f"BLOCKED from Shopping & Ads serving ({evaluation['perturbation_label']}). "
            f"Composite {evaluation['composite_score']:.1f}/100 fails merchant accuracy and brand safety bars."
        )
        serving_action = "Reject candidate, log failure telemetry, and trigger controlled regeneration with ROI garment lock."

    return {
        "source": "deterministic_policy_engine",
        "model_id": "appareleval-policy-v1",
        "verdict": verdict,
        "summary": summary,
        "findings": findings,
        "recommended_serving_action": serving_action,
        "eligible_surfaces": surf["eligible_surfaces"],
        "blocked_surfaces": surf["blocked_surfaces"],
    }


def generate_bedrock_critique(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Invoke Amazon Bedrock us.amazon.nova-lite-v1:0 for multimodal policy critique, with deterministic fallback."""
    t0 = time.perf_counter()
    fallback = _deterministic_policy_critique(evaluation)

    if os.environ.get("APPARELEVAL_DISABLE_BEDROCK", "").lower() in ("1", "true", "yes"):
        fallback["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return fallback

    try:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "bedrock-runtime",
            region_name=BEDROCK_REGION,
            config=Config(connect_timeout=4, read_timeout=10, retries={"max_attempts": 1}),
        )
        sku = evaluation["sku"]
        axes = evaluation["axes"]
        color = axes["color_fidelity"]
        attr = axes["attribute_consistency"]
        art = axes["artifact_integrity"]
        surf = axes["surface_policy"]

        prompt = (
            "You are a Staff Multimodal GenAI Quality Engineer for Shopping & Ads virtual try-on.\n"
            "Given this structured quality gate measurement for a real merchant apparel SKU, produce a crisp "
            "3-sentence production policy critique covering (1) CIELAB color fidelity impact, "
            "(2) structured feed & visual artifact risks, and (3) exact surface launch & serving recommendation.\n"
            "Do not use markdown bullet lists or emojis. Keep it under 95 words.\n\n"
            f"SKU: {sku.get('productDisplayName')} (ID {sku.get('id')})\n"
            f"Attributes: {sku.get('gender')} | {sku.get('masterCategory')} > {sku.get('articleType')} | "
            f"Color={sku.get('baseColour')} | Season={sku.get('season')} | Usage={sku.get('usage')}\n"
            f"Scenario: {evaluation.get('perturbation_label')} (Verdict={evaluation.get('verdict')}, "
            f"Composite={evaluation.get('composite_score')}/100)\n"
            f"Color Fidelity: dE2000={color['delta_e_2000']} (threshold 6.0 JND), source={color['source_hex']}, "
            f"candidate={color['candidate_hex']}, score={color['fidelity_score']}/100\n"
            f"Attribute Consistency: {attr['score']}/100, mismatches={attr['mismatched_fields']}\n"
            f"Artifact Integrity: {art['score']}/100, flags={art['defect_flags']}\n"
            f"Surface Eligibility: eligible={surf['eligible_surfaces']}, blocked={surf['blocked_surfaces']}"
        )

        resp = client.converse(
            modelId=BEDROCK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 180, "temperature": 0.2},
        )
        text_blocks = resp.get("output", {}).get("message", {}).get("content", [])
        critique_text = " ".join(b.get("text", "").strip() for b in text_blocks if b.get("text")).strip()
        if not critique_text:
            raise RuntimeError("Empty Bedrock response")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "source": "amazon_bedrock",
            "model_id": BEDROCK_MODEL_ID,
            "region": BEDROCK_REGION,
            "latency_ms": latency_ms,
            "verdict": evaluation["verdict"],
            "summary": critique_text,
            "findings": fallback["findings"],
            "recommended_serving_action": fallback["recommended_serving_action"],
            "eligible_surfaces": surf["eligible_surfaces"],
            "blocked_surfaces": surf["blocked_surfaces"],
        }
    except Exception as exc:
        fallback["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        fallback["fallback_reason"] = type(exc).__name__
        return fallback


def handle_api_request(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """Shared API router for both local HTTP server and AWS Lambda Function URL."""
    clean_path = path.rstrip("/") or "/"
    payload = body or {}

    if method == "OPTIONS":
        return 200, {"ok": True}

    if method == "GET" and clean_path == "/api/health":
        data = load_catalog_data()
        return 200, {
            "status": "ok",
            "service": "appareleval-api",
            "version": "1.0.0",
            "total_skus": data.get("dataset", {}).get("total_skus", 0),
            "gallery_skus": len(data.get("gallery_skus", [])),
            "bedrock_model": BEDROCK_MODEL_ID,
        }

    if method == "GET" and clean_path == "/api/overview":
        data = load_catalog_data()
        bench = load_benchmark_data()
        pareto = recommend_serving_profile(max_p95_ms=320.0, min_win_rate=85.0, min_color_pass_rate=90.0)
        return 200, {
            "dataset": data.get("dataset", {}),
            "rollups": data.get("rollups", {}),
            "gallery_skus": data.get("gallery_skus", []),
            "perturbations": [
                {
                    "id": k,
                    "label": v["label"],
                    "description": v["description"],
                }
                for k, v in PERTURBATION_MODES.items()
            ],
            "surfaces": list(SURFACES),
            "pareto": pareto,
            "benchmarks": bench,
        }

    if method == "POST" and clean_path == "/api/catalog/search":
        data = load_catalog_data()
        res = hybrid_catalog_search(
            catalog=data.get("gallery_skus", []),
            query=str(payload.get("query", "")),
            target_hex=payload.get("target_hex") or None,
            gender=payload.get("gender") or None,
            category=payload.get("category") or None,
            season=payload.get("season") or None,
            usage=payload.get("usage") or None,
            max_delta_e=float(payload["max_delta_e"]) if payload.get("max_delta_e") not in (None, "") else None,
            limit=int(payload.get("limit", 24)),
        )
        return 200, res

    if method == "POST" and clean_path == "/api/gate/evaluate":
        sku = _find_sku(payload.get("sku_id"))
        perturbation = str(payload.get("perturbation", "clean_tryon"))
        severity = float(payload.get("severity", 1.0))
        custom_hex = payload.get("custom_candidate_hex") or None
        result = evaluate_candidate(
            sku=sku,
            perturbation=perturbation,
            severity=severity,
            custom_candidate_hex=custom_hex,
        )
        return 200, result

    if method == "POST" and clean_path == "/api/gate/critique":
        sku = _find_sku(payload.get("sku_id"))
        perturbation = str(payload.get("perturbation", "clean_tryon"))
        severity = float(payload.get("severity", 1.0))
        custom_hex = payload.get("custom_candidate_hex") or None
        evaluation = evaluate_candidate(
            sku=sku,
            perturbation=perturbation,
            severity=severity,
            custom_candidate_hex=custom_hex,
        )
        critique = generate_bedrock_critique(evaluation)
        return 200, {
            "evaluation": evaluation,
            "critique": critique,
        }

    if method == "POST" and clean_path == "/api/pareto/recommend":
        max_p95 = float(payload.get("max_p95_ms", 320.0))
        min_win = float(payload.get("min_win_rate", 85.0))
        min_color = float(payload.get("min_color_pass_rate", 90.0))
        return 200, recommend_serving_profile(
            max_p95_ms=max_p95,
            min_win_rate=min_win,
            min_color_pass_rate=min_color,
        )

    return 404, {"error": f"Route not found: {method} {clean_path}"}


def lambda_handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    """AWS Lambda Function URL (Payload v2.0) handler."""
    req_ctx = event.get("requestContext", {})
    http_info = req_ctx.get("http", {})
    method = str(http_info.get("method") or event.get("httpMethod") or "GET").upper()
    path = str(event.get("rawPath") or event.get("path") or "/")

    body_dict: dict[str, Any] = {}
    raw_body = event.get("body")
    if raw_body:
        if event.get("isBase64Encoded"):
            import base64

            raw_body = base64.b64decode(raw_body).decode("utf-8", errors="replace")
        try:
            body_dict = json.loads(raw_body)
        except json.JSONDecodeError:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
                "body": json.dumps({"error": "Invalid JSON request body"}),
            }

    try:
        status, resp_body = handle_api_request(method, path, body_dict)
    except Exception as exc:
        status = 500
        resp_body = {"error": str(exc)}

    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json; charset=utf-8",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Cache-Control": "no-store",
        },
        "body": json.dumps(resp_body),
    }


class ApparelEvalHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        encoded = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(encoded)

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        target = (WEB_DIR / clean).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(404, "Not Found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_OPTIONS(self) -> None:
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/"):
            status, body = handle_api_request("GET", parsed.path, {})
            self._send_json(status, body)
        else:
            self._serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        status, resp = handle_api_request("POST", parsed.path, body)
        self._send_json(status, resp)


def run_server(host: str = "127.0.0.1", port: int = 8089) -> None:
    server = ThreadingHTTPServer((host, port), ApparelEvalHandler)
    print(f"ApparelEval Studio listening at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8089"))
    run_server(port=port)
