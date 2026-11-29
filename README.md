# ApparelEval — Generative Media AI & Apparel ML Workbench

**Live Interactive Workbench:** https://d3fztnoimmb298.cloudfront.net

An end-to-end **Generative Media AI & Computer Vision** system for apparel virtual try-on, garment recoloring, and multimodal visual search — built directly on **real AWS Bedrock Stability Diffusion models (`us-west-2`)**, **Google SigLIP (`google/siglip-base-patch16-224`)**, **Amazon Bedrock Nova Lite Vision**, and **44,072 real fashion SKUs** from Hugging Face.

![ApparelEval System Architecture](docs/architecture.svg)

---

## Real Production Failure Modes Solved (Measured Live)

Running real AWS Bedrock Stability Diffusion models on HD fashion model photos exposed two critical production failure modes that naive generative pipelines miss:

1. **Face & Identity Drift (`us.stability.stable-image-search-replace-v1:0`)**: Unconstrained garment swaps let the diffusion denoiser attend across the full canvas and alter the model's face, hair, and skin tone.
2. **Non-Target Garment Dye Bleed (`us.stability.stable-image-search-recolor-v1:0`)**: Semantic recoloring preserves the face well, but frequently bleeds fabric dye onto adjacent trousers/jeans below the waistline.
3. **Mask-Locked Torso Inpainting Fix (`remove-background` + Torso ROI Mask + `us.stability.stable-image-inpaint-v1:0`)**: Intersecting foreground segmentation alpha masks with a strict torso ROI and pixel-locking non-target regions achieves **`1.000` Face-Region SSIM** and **`1.000` Lower-Body SSIM** while generating photorealistic garment edits.

---

## Core Engineering Modules

- **Real Diffusion & Computer Vision Eval Pipeline (`benchmarks/run_real_genmedia_pipeline.py`)**
  - Runs 4 live AWS Bedrock Stability models (`remove-background`, `search-replace`, `search-recolor`, `inpaint`) across HD fashion model photos and stores real generated outputs in `web/generated/`.
  - Computes real **768-dim Google SigLIP (`google/siglip-base-patch16-224`)** image & text embeddings (`SigLIP-I`, `SigLIP-T`), **Face-Region SSIM**, **Lower-Body Bleed SSIM**, **PSNR**, and wall-clock Bedrock inference latencies.
- **Live Bedrock Generative Studio & Nova Vision Judge (`appareleval/server.py`)**
  - `POST /api/genmedia/generate` — Live on-demand AWS Bedrock Stability diffusion edit (`mask_locked_inpaint`, `search_recolor`, or `search_replace`) + automatic multimodal **Amazon Bedrock Nova Lite Vision Judge** reading BOTH real JPEGs directly.
  - `POST /api/genmedia/vision-judge` — Live visual audit comparing ground-truth and generated JPEGs for identity preservation and dye bleed.
  - `POST /api/visual-search` — Real Google SigLIP **Image-to-Image** and **Text-to-Image** multimodal apparel retrieval.
- **Serverless AWS Architecture (`infra/deploy_cloudfront.sh`)**
  - CloudFront + Private S3 (OAC) + AWS Lambda Function URL (`60s` timeout, `512 MB`) + On-Demand AWS Bedrock (`$0.00/mo` idle).

---

## Quickstart

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Start local workbench at http://127.0.0.1:8089
python3 -m appareleval.server
```
