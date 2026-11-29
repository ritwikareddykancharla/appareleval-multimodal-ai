# ApparelEval — Multimodal GenAI Shopping Quality Gate & Serving Pareto Studio

**Live Interactive Studio:** https://d3fztnoimmb298.cloudfront.net

ApparelEval is a production evaluation, color-fidelity, and serving-optimization studio for generative virtual try-on and lifestyle shopping creatives. Grounded directly in **44,072 real fashion product SKUs** from [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small), it enforces perceptual CIELAB dye accuracy (`CIEDE2000 <= 6.0 JND`), structured merchant-feed attribute consistency, brand-logo & anatomy artifact detection, and multi-surface policy routing across **Search, Shopping, Ads, YouTube, and Chrome**.

![ApparelEval System Architecture](docs/architecture.svg)

## Core Engineering Modules

- **`appareleval/color_metrics.py`** — Exact `sRGB <-> CIE XYZ (D65) <-> CIELAB (L*, a*, b*)`, `CIE76`, and Sharma–Wu–Dalal `CIEDE2000` perceptual color-difference engine with foreground pixel extraction that strips studio-white catalog backdrops and rejects garment dye shifts exceeding `6.0 JND`.
- **`appareleval/quality_gate.py`** — 4-axis multimodal quality gate scoring generated try-on and lifestyle creatives across:
  1. **Color Fidelity** (`CIEDE2000` & `CIE76` vs. real HF product pixel Lab centroid)
  2. **Structured Attribute Consistency** (`articleType`, `baseColour`, `gender`, `season`, `usage`)
  3. **Logo / Pattern / Anatomy Artifact Check** (chest insignia warping, fabric weave seams, hand anatomy, occlusion)
  4. **Multi-Surface Policy Compliance** (`Search`, `Shopping`, `Ads`, `YouTube`, `Chrome`)
- **`appareleval/retrieval_pareto.py`** — Hybrid visual-color (`CIEDE2000`) + attribute catalog retriever paired with a **Serving Quality-vs-Latency Pareto Optimizer** comparing `20-Step Diffusion (FP16)`, `12-Step DPM-Solver++ (BF16)`, `8-Step Distilled (FP8)`, `6-Step Adversarial Distill (FP8)`, `4-Step Consistency/LCM (INT8)`, and `2-Step Turbo Draft (INT8)`.
- **`appareleval/server.py`** — Unified HTTP server & AWS Lambda origin handler exposing `/api/health`, `/api/overview`, `/api/catalog/search`, `/api/gate/evaluate`, `/api/gate/critique` (live Amazon Bedrock `us.amazon.nova-lite-v1:0` with deterministic fallback), and `/api/pareto/recommend`.

## Measured 44,072-SKU Hugging Face Benchmarks

| Benchmark | Real Measured Result | Notes |
| --- | --- | --- |
| **HF Fashion Corpus** | **44,072 SKUs** (`258.92 MiB` / `271.5 MB`) | 2 Parquet shards, `141` article types, `46` base colours |
| **DuckDB Full-Corpus Rollup** | **32.48 ms** (`74.05 ms` full scan) | Aggregated across gender, category, colour, season, usage |
| **Pixel CIELAB Extraction** | **1,760.0 img/s** | Measured over 1,000 real HF product images (`24` thumbs = `27.6 KB`) |
| **CIEDE2000 Engine Throughput** | **226,241.4 ops/s** (`p95: 4.04 us`) | Verified against Sharma–Wu–Dalal (2005) reference pairs |
| **4-Axis Quality Gate Throughput** | **21,773.8 SKUs/s** (`p95: 0.113 ms`) | `100.0%` clean pass rate, `100.0%` color-shift block rate over 44,072 SKUs |
| **Hybrid Color + Attribute Retrieval** | **p50: 0.54 ms / p95: 1.78 ms** | Combined lexical taxonomy + exact CIEDE2000 ranking |
| **Serving Pareto Knee** | **8-Step Distilled (FP8) @ 285 ms p95** | **3.12x** faster & **67.5%** lower GPU spend vs. 20-step teacher (`$1,340` vs `$4,120 / 1M`) |

## Quickstart

```bash
# Run the full unit & integration test suite
python3 -m unittest discover -s tests -v

# Re-run benchmarks
python3 benchmarks/run_benchmarks.py

# Launch the local studio on http://127.0.0.1:8089
python3 -m appareleval.server
```

## Serverless AWS Deployment

Deploy to CloudFront + Private S3 (OAC) + AWS Lambda Function URL (`/api/*`) + On-Demand Amazon Bedrock:

```bash
./infra/deploy_cloudfront.sh
```
